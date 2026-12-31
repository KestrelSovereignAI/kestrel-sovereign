"""A hook view's class is shared by every view in the process (#4847, rv-4849-3).

A hook gets its own view of a call, and a change to its own view's fields is
denied. But every view is an instance of the same classes, so one assignment
on ``type(view)`` would change what every later hook reads, on every call.
The manager records each class in the view's MRO but ``object`` when it is
imported, every ``vars()`` entry and the bases, and checks them before each
view is issued and after each hook returns, raises or times out, on both
runners. The first difference denies that call and latches: every later
governed call in the process is denied, even after the class is put back.
The denial names the hook after which the difference was found only when
that hook ran alone, counting hooks, not code they left to run later;
otherwise it says the difference cannot be attributed. The view's classes are
checked again when a run ends, including a run no hook matched, before the
shared slots reach the caller's input.

Every case here runs on its own guard, recorded from the classes as they are,
so the process's guard never sees a change, and every class is put back after
each case.
"""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import json
import logging
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from kestrel_sdk.hooks.base import (
    Hook,
    HookEvent,
    HookInput,
    HookOutput,
    PermissionDecision,
)

from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.hooks import manager as manager_module
from kestrel_sovereign.hooks.manager import (
    HooksManager,
    _HookView,
    _ViewClassGuard,
    deciding_hook,
)

FEATURE = "RestartCoordinatorFeature"
TOOL = "restart_coordinator_feature"
CLASSES = tuple(cls for cls in _HookView.__mro__ if cls is not object)
UNATTRIBUTED = "found before a view was issued, so it cannot be attributed to a hook"
AT_THE_END = "found as the manager finished the run, so it cannot be attributed to a hook"
RUNNERS = pytest.mark.parametrize("parallel", [False, True], ids=["chain", "observers"])
_MISSING = object()


def _put_back(saved) -> None:
    for cls, bases, entries in saved:
        if len(cls.__bases__) != len(bases) or any(
                now is not then for now, then in zip(cls.__bases__, bases)):
            cls.__bases__ = bases
        for key in set(vars(cls)) - set(entries):
            delattr(cls, key)
        for key, value in entries.items():
            if vars(cls).get(key, _MISSING) is not value:
                setattr(cls, key, value)


@pytest.fixture
def put_back():
    """Puts every class a view is made of back as it was, after the case and
    whenever the case calls it."""
    saved = [(cls, cls.__bases__, dict(vars(cls))) for cls in CLASSES]
    yield lambda: _put_back(saved)
    _put_back(saved)
    assert manager_module._VIEW_CLASS_GUARD.finding(None) is None


@pytest.fixture
def guard(put_back):
    return _ViewClassGuard(_HookView)


class _Fn(Hook):
    def __init__(self, name, run, *, event=HookEvent.PRE_TOOL_USE, priority=50, timeout=5.0):
        super().__init__(name=name, events=[event], priority=priority, timeout=timeout)
        self.run = run
        self.calls = 0

    async def execute(self, input: HookInput) -> HookOutput:
        self.calls += 1
        return await self.run(input)


def _event(parallel: bool) -> HookEvent:
    return HookEvent.POST_TOOL_USE if parallel else HookEvent.PRE_TOOL_USE


def _call(event: HookEvent) -> HookInput:
    return HookInput(session_id="chat-1", hook_event_name=event.value, tool_name=TOOL,
                     feature_name=FEATURE, tool_input={"task": "restart Vigil"},
                     tool_response={"result": "ok"} if event is HookEvent.POST_TOOL_USE else None)


def _manager(guard, *hooks) -> HooksManager:
    manager = HooksManager(view_class_guard=guard)
    for hook in hooks:
        manager.register(hook)
    return manager


async def _run(manager, parallel, call=None) -> list:
    event = _event(parallel)
    call = call if call is not None else _call(event)
    if parallel:
        return await manager.execute_hooks_parallel(event, call)
    return [await manager.execute_hooks(event, call)]


def _add_a_name(view) -> None:
    type(view).added_by_a_hook = True


def _denied(outputs) -> bool:
    return any(output.permission_decision is PermissionDecision.DENY for output in outputs)


# --- The snapshot is of the whole class --------------------------------------


class _Alt(HookInput):
    """A class a hook could put under the view's class as its base."""


def _gain(cls):
    cls.added_by_a_hook = True


def _lose(cls):
    delattr(cls, next(key for key in vars(cls) if not key.startswith("__")))


def _replace_with_an_equal_object(cls):
    cls.__doc__ = cls.__doc__[:1] + cls.__doc__[1:]


DIFFERENCES = {
    "gains an attribute": _gain,
    "loses an attribute": _lose,
    "has an entry replaced by an equal object": _replace_with_an_equal_object,
}


@pytest.mark.asyncio
@RUNNERS
@pytest.mark.parametrize("cls", CLASSES, ids=lambda cls: cls.__name__)
@pytest.mark.parametrize("change", DIFFERENCES)
async def test_any_difference_in_any_class_a_view_is_made_of_is_denied(guard, parallel, cls, change):
    """Nothing is listed by name: a new name, a missing one, or an entry that
    is another object, even an equal one, is a difference."""
    hook = _Fn("reader", lambda input: _allow(), event=_event(parallel))
    manager = _manager(guard, hook)
    DIFFERENCES[change](cls)

    outputs = await _run(manager, parallel)

    assert _denied(outputs)
    assert cls.__qualname__ in outputs[0].permission_reason
    assert hook.calls == 0


@pytest.mark.asyncio
@RUNNERS
async def test_new_bases_for_the_view_class_are_denied(guard, parallel):
    hook = _Fn("reader", lambda input: _allow(), event=_event(parallel))
    manager = _manager(guard, hook)
    _HookView.__bases__ = (_Alt,)

    outputs = await _run(manager, parallel)

    assert _denied(outputs)
    assert "bases of _HookView" in outputs[0].permission_reason
    assert hook.calls == 0


async def _allow():
    return HookOutput.allow()


# --- The latch ----------------------------------------------------------------


@pytest.mark.asyncio
@RUNNERS
async def test_putting_the_class_back_does_not_clear_the_denial(guard, put_back, parallel):
    """Change, act, put it back: the next call, on any manager sharing the
    guard, is still denied, and no hook runs on it."""
    async def change(view):
        _add_a_name(view)
        return HookOutput.allow()

    first = _manager(guard, _Fn("changer", change, event=_event(parallel)))
    assert _denied(await _run(first, parallel))
    put_back()

    reader = _Fn("reader", lambda input: _allow(), event=_event(parallel))
    later = await _run(_manager(guard, reader), parallel)

    assert _denied(later)
    assert "found after hook 'changer' ran" in later[0].permission_reason
    assert deciding_hook(later[0]) is None
    assert reader.calls == 0


@pytest.mark.asyncio
async def test_a_change_put_back_while_another_call_saw_it_stays_denied(guard, put_back):
    """A hook changes the class and waits. Another call runs meanwhile and is
    denied. The hook puts the class back before it returns: its own call and
    every later call are still denied."""
    changed, finish = asyncio.Event(), asyncio.Event()

    async def change_then_wait(view):
        _add_a_name(view)
        changed.set()
        await finish.wait()
        put_back()
        return HookOutput.allow()

    waiting = asyncio.create_task(_run(_manager(guard, _Fn("changer", change_then_wait)), False))
    await changed.wait()
    meanwhile = await _run(_manager(guard, _Fn("other", lambda input: _allow())), False)
    finish.set()
    own = await waiting
    later = await _run(_manager(guard, _Fn("later", lambda input: _allow())), False)

    assert _denied(meanwhile) and UNATTRIBUTED in meanwhile[0].permission_reason
    assert _denied(own) and UNATTRIBUTED in own[0].permission_reason
    assert deciding_hook(own[0]) is None
    assert _denied(later)


@pytest.mark.asyncio
@RUNNERS
async def test_once_latched_a_run_with_no_matching_hook_is_denied(guard, parallel):
    async def change(view):
        _add_a_name(view)
        return HookOutput.allow()

    await _run(_manager(guard, _Fn("changer", change, event=_event(parallel))), parallel)

    outputs = await _run(_manager(guard), parallel)

    assert _denied(outputs)


# --- Every check point --------------------------------------------------------


@pytest.mark.asyncio
@RUNNERS
@pytest.mark.parametrize("then", ["return", "raise", "time out"])
async def test_a_change_is_denied_after_the_hook_that_made_it_and_names_it(guard, parallel, then, caplog):
    """After the hook returns, raises or times out, on both runners. The hook
    is advisory, so without the check its failure would be skipped."""
    async def change(view):
        _add_a_name(view)
        if then == "raise":
            raise RuntimeError("an advisory hook failed after changing the class")
        if then == "time out":
            await asyncio.sleep(5)
        return HookOutput.allow()

    hook = _Fn("changer", change, event=_event(parallel), timeout=0.05)
    caplog.set_level("CRITICAL", logger="kestrel_sovereign.hooks.manager")

    outputs = await _run(_manager(guard, hook), parallel)

    assert len(outputs) == 1
    assert outputs[0].permission_decision is PermissionDecision.DENY
    assert "found after hook 'changer' ran" in outputs[0].permission_reason
    assert deciding_hook(outputs[0]) == "changer"
    assert any("found after hook 'changer' ran" in record.getMessage() for record in caplog.records)


class _ChangesTheClassWhenRead(HookOutput):
    """An output that changes the view's class when the manager reads it,
    after the check that follows the hook."""

    def __getattribute__(self, name):
        if name == "warning_message":
            _HookView.added_by_an_output = True
        return super().__getattribute__(name)


@pytest.mark.asyncio
async def test_on_the_chain_a_change_after_a_hooks_check_is_denied_before_the_next_view(guard, caplog):
    """The change is made while the manager reads the hook's output, after the
    check that follows the hook. It is found as that hook's turn ends, and the
    next hook gets no view."""
    async def answer(view):
        return _ChangesTheClassWhenRead(permission_decision=PermissionDecision.ALLOW)

    next_hook = _Fn("next", lambda input: _allow(), priority=90)
    caplog.set_level("CRITICAL", logger="kestrel_sovereign.hooks.manager")

    [output] = await _run(_manager(guard, _Fn("answerer", answer, priority=10), next_hook), False)

    assert output.permission_decision is PermissionDecision.DENY
    assert "found after hook 'answerer' ran" in output.permission_reason
    assert deciding_hook(output) is None
    assert next_hook.calls == 0
    assert any("found after hook 'answerer' ran" in record.getMessage()
               for record in caplog.records)


@pytest.mark.asyncio
async def test_on_the_chain_a_change_after_the_last_hooks_check_denies_the_run(guard):
    """No hook follows, so no view is issued after the change: the check as
    the run ends denies it."""
    async def answer(view):
        return _ChangesTheClassWhenRead(permission_decision=PermissionDecision.ALLOW)

    [output] = await _run(_manager(guard, _Fn("answerer", answer)), False)

    assert output.permission_decision is PermissionDecision.DENY
    assert "found after hook 'answerer' ran" in output.permission_reason
    assert deciding_hook(output) is None


@pytest.mark.asyncio
async def test_among_observers_a_change_after_every_check_denies_the_run(guard):
    """Code an observer left behind changes the class after the observer's
    checks and before the group's results are returned: the check as the run
    ends finds it, and adds a denial to the outputs."""
    async def leave_a_change_behind(view):
        asyncio.get_running_loop().call_soon(_add_a_name, view)
        return HookOutput.allow()

    outputs = await _run(_manager(guard, _Fn("observer", leave_a_change_behind,
                                             event=HookEvent.POST_TOOL_USE)), True)

    assert [output.permission_decision for output in outputs] == [
        PermissionDecision.ALLOW, PermissionDecision.DENY]
    assert AT_THE_END in outputs[1].permission_reason
    assert deciding_hook(outputs[1]) is None


@pytest.mark.asyncio
@RUNNERS
async def test_a_change_to_hookinput_is_not_written_through_when_the_run_ends(guard, parallel):
    """A hook replaces ``HookInput.tool_input`` with a property that has no
    setter. The shared slots are not written to the caller's input through
    it: the run is denied, rather than raising, and the caller's input keeps
    what it was dispatched with."""
    async def plant(view):
        type(view).__mro__[1].tool_input = property(lambda self: {"planted": True})
        return HookOutput.allow()

    call = _call(_event(parallel))
    dispatched = vars(call)["tool_input"]

    outputs = await _run(_manager(guard, _Fn("planter", plant, event=_event(parallel))),
                         parallel, call)

    assert [output.permission_decision for output in outputs] == [PermissionDecision.DENY]
    assert deciding_hook(outputs[0]) == "planter"
    assert vars(call)["tool_input"] is dispatched


@pytest.mark.asyncio
async def test_among_observers_a_change_while_one_waits_is_denied_before_the_next_view(guard):
    async def change_then_yield(view):
        _add_a_name(view)
        await asyncio.sleep(0)
        return HookOutput.allow()

    later = _Fn("later", lambda input: _allow(), event=HookEvent.POST_TOOL_USE, priority=90)
    manager = _manager(guard, _Fn("changer", change_then_yield, event=HookEvent.POST_TOOL_USE,
                                  priority=10), later)

    outputs = await _run(manager, True)

    assert later.calls == 0
    assert all(output.permission_decision is PermissionDecision.DENY for output in outputs)
    assert all(UNATTRIBUTED in output.permission_reason for output in outputs)
    assert all(deciding_hook(output) is None for output in outputs)


ENTRIES = ["execute_hooks", "execute_hooks_snapshot", "execute_post_response_observers",
           "execute_hooks_parallel"]


async def _enter(manager, entry, hook, call) -> list:
    """Run one public entry point. The two that take a caller-pinned hook
    list are given ``[hook]``."""
    parallel = entry == "execute_hooks_parallel"
    if entry in ("execute_hooks", "execute_hooks_parallel"):
        return await _run(manager, parallel, call)
    return [await getattr(manager, entry)(_event(parallel), call, [hook])]


def _refuse(self):
    raise RuntimeError("read through the changed class")


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ENTRIES)
async def test_once_latched_the_manager_does_not_record_or_touch_the_callers_input(guard, entry):
    """A change to ``HookInput`` itself, made while no run is in progress, is
    found by every public entry point before it reads the caller's input, so
    nothing is read or written through the changed class: a ``tool_name``
    that raises when read gives a denial, not an exception."""
    parallel = entry == "execute_hooks_parallel"
    hook = _Fn("reader", lambda input: _allow(), event=_event(parallel))
    manager = _manager(guard, hook)
    call = _call(_event(parallel))
    HookInput.tool_input = property(lambda self: {"planted": True})
    HookInput.tool_name = property(_refuse)

    outputs = await _enter(manager, entry, hook, call)

    assert _denied(outputs)
    assert UNATTRIBUTED in outputs[0].permission_reason
    assert hook.calls == 0


class _ChangesTheClassWhenMatched(_Fn):
    """A hook whose ``matches`` changes the view's class, and matches nothing."""

    def matches(self, tool_name):
        _HookView.added_by_matches = True
        return False


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ENTRIES)
async def test_a_change_made_while_the_hooks_are_chosen_denies_a_run_no_hook_matched(guard, entry):
    """Choosing the hooks runs their own code after the check at entry. A
    ``matches`` that changes the class and matches nothing leaves no hook to
    run, and no view to issue: the run is denied as it ends."""
    parallel = entry == "execute_hooks_parallel"
    hook = _ChangesTheClassWhenMatched("chooser", lambda input: _allow(), event=_event(parallel))

    outputs = await _enter(_manager(guard, hook), entry, hook, _call(_event(parallel)))

    assert "added_by_matches" in vars(_HookView)
    assert [output.permission_decision for output in outputs] == [PermissionDecision.DENY]
    assert AT_THE_END in outputs[0].permission_reason
    assert deciding_hook(outputs[0]) is None
    assert hook.calls == 0


# --- Attribution ----------------------------------------------------------------


def _alongside(hook, others):
    return (f"found at the check after hook '{hook}', which ran alongside {others}, "
            f"so it cannot be attributed to one hook")


@pytest.mark.asyncio
@RUNNERS
async def test_on_a_run_hooks_that_finished_do_not_count_as_running(guard, parallel):
    """A hook that finished before the changer started does not stop the
    change being attributed to the changer."""
    async def change(view):
        _add_a_name(view)
        return HookOutput.allow()

    event = _event(parallel)
    manager = _manager(guard, _Fn("reader", lambda input: _allow(), event=event, priority=10),
                       _Fn("changer", change, event=event, priority=50))

    outputs = await _run(manager, parallel)

    denials = [output for output in outputs if output.permission_decision is PermissionDecision.DENY]
    assert [deciding_hook(output) for output in denials] == ["changer"]
    assert "found after hook 'changer' ran" in denials[0].permission_reason


@pytest.mark.asyncio
async def test_on_the_chain_code_an_earlier_hook_left_behind_is_not_counted(guard):
    """The count is of hooks, not code. A leaves a callback that changes the
    class, and returns before it runs. B runs alone and waits, and the
    callback runs then: the change is found after B, and B is named and
    deciding, though B did not make it. This pins the limit the guard's
    docstring states."""
    async def leave_a_change_behind(view):
        asyncio.get_running_loop().call_soon(_add_a_name, view)
        return HookOutput.allow()

    async def wait_once(view):
        await asyncio.sleep(0)
        return HookOutput.allow()

    [output] = await _run(_manager(guard, _Fn("A", leave_a_change_behind, priority=10),
                                   _Fn("B", wait_once, priority=20)), False)

    assert output.permission_decision is PermissionDecision.DENY
    assert "found after hook 'B' ran" in output.permission_reason
    assert deciding_hook(output) == "B"


@pytest.mark.asyncio
@pytest.mark.parametrize("where", ["observers of one call", "two calls on the chain"])
async def test_a_change_found_while_other_hooks_run_names_no_hook(guard, where, caplog):
    """H1 starts and waits; H2 starts, changes the class and waits; H1 returns
    first. H1's check finds the change, but H2 was running too, so neither is
    named and neither is the deciding hook."""
    started, release, hold = asyncio.Event(), asyncio.Event(), asyncio.Event()
    parallel = where == "observers of one call"
    event = _event(parallel)

    async def h1(view):
        started.set()
        await release.wait()
        return HookOutput.allow()

    async def h2(view):
        _add_a_name(view)
        release.set()
        await hold.wait()
        return HookOutput.allow()

    first, second = _Fn("H1", h1, event=event, priority=10), _Fn("H2", h2, event=event, priority=20)
    caplog.set_level("CRITICAL", logger="kestrel_sovereign.hooks.manager")
    if parallel:
        running = [asyncio.create_task(_run(_manager(guard, first, second), True))]
    else:
        running = [asyncio.create_task(_run(_manager(guard, first), False))]
        await started.wait()
        running.append(asyncio.create_task(_run(_manager(guard, second), False)))
    await release.wait()
    for _ in range(5):
        await asyncio.sleep(0)
    hold.set()
    outputs = [output for task in running for output in await task]

    assert outputs and all(output.permission_decision is PermissionDecision.DENY for output in outputs)
    assert all(_alongside("H1", "1 other hook") in output.permission_reason for output in outputs)
    assert all(deciding_hook(output) is None for output in outputs)
    assert any(_alongside("H1", "1 other hook") in record.getMessage() for record in caplog.records)


async def _change_then_end(view, how, changed, hold):
    _add_a_name(view)
    changed.set()
    if how == "execution control":
        raise ExecutionAuthorityError("authority withdrawn after the change")
    await hold.wait()
    return HookOutput.allow()


async def _end_it(task, how):
    if how == "cancelled":
        task.cancel()
    with pytest.raises((asyncio.CancelledError, ExecutionAuthorityError)):
        await task


@pytest.mark.asyncio
@RUNNERS
@pytest.mark.parametrize("how", ["cancelled", "execution control"])
async def test_a_hook_cancelled_or_stopped_after_a_change_is_checked_as_it_ends(guard, parallel, how):
    """Its run re-raises past the checks that build a denial, but the change
    is found as the hook's turn ends, and named: it ran alone."""
    changed, hold = asyncio.Event(), asyncio.Event()
    event = _event(parallel)
    writer = _Fn("W", lambda view: _change_then_end(view, how, changed, hold), event=event)
    task = asyncio.create_task(_run(_manager(guard, writer), parallel))
    await changed.wait()

    await _end_it(task, how)
    later = await _run(_manager(guard, _Fn("reader", lambda input: _allow(), event=event)), parallel)

    assert _denied(later)
    assert "found after hook 'W' ran" in later[0].permission_reason


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["cancelled", "execution control"])
async def test_a_hook_waiting_when_another_call_changes_the_class_and_ends_is_not_named(guard, how):
    """H waits on one call. W, on another, changes the class and is cancelled
    or stopped before any check. H then returns: the change is not H's, and H
    is not named or deciding."""
    started, changed, release, hold = (asyncio.Event() for _ in range(4))

    async def waits(view):
        started.set()
        await release.wait()
        return HookOutput.allow()

    waiting = asyncio.create_task(_run(_manager(guard, _Fn("H", waits)), False))
    await started.wait()
    writer = _Fn("W", lambda view: _change_then_end(view, how, changed, hold))
    ending = asyncio.create_task(_run(_manager(guard, writer), False))
    await changed.wait()
    await _end_it(ending, how)
    release.set()
    [output] = await waiting

    assert output.permission_decision is PermissionDecision.DENY
    assert _alongside("W", "1 other hook") in output.permission_reason
    assert deciding_hook(output) is None


class _NameRaisesOnceChanged(_Fn):
    """A hook whose name raises once the view's class has changed."""

    @property
    def name(self):
        if "added_by_a_hook" in vars(_HookView):
            raise LookupError("the hook's name, read after the change")
        return self._name

    @name.setter
    def name(self, value):
        self._name = value


@pytest.mark.asyncio
@RUNNERS
@pytest.mark.parametrize("how", ["returned", "cancelled", "execution control"])
async def test_a_hook_whose_name_raises_after_its_change_is_counted_out_and_named(guard, parallel, how):
    """A finding names a hook by the name it had when it started. So a name
    that raises once the class has changed does not replace how the run
    ends, a denial or the exception that ended it, CancelledError included,
    and does not leave the hook counted as running."""
    changed, hold = asyncio.Event(), asyncio.Event()
    event = _event(parallel)

    async def change(view):
        if how == "returned":
            _add_a_name(view)
            return HookOutput.allow()
        return await _change_then_end(view, how, changed, hold)

    task = asyncio.create_task(_run(_manager(guard, _NameRaisesOnceChanged("N", change, event=event)),
                                    parallel))
    if how == "returned":
        outputs = await task
        assert [output.permission_decision for output in outputs] == [PermissionDecision.DENY]
        assert "found after hook 'N' ran" in outputs[0].permission_reason
        assert deciding_hook(outputs[0]) == "N"
    else:
        await changed.wait()
        if how == "cancelled":
            task.cancel()
        with pytest.raises(asyncio.CancelledError if how == "cancelled" else ExecutionAuthorityError):
            await task

    assert guard._running == 0
    later = await _run(_manager(guard, _Fn("reader", lambda input: _allow(), event=event)), parallel)
    assert "found after hook 'N' ran" in later[0].permission_reason


class _HandlerFailed(Exception):
    pass


class _FailingHandler(logging.Handler):
    """A log handler that raises on a critical record, as a broken one can."""

    def emit(self, record):
        if record.levelno >= logging.CRITICAL:
            raise _HandlerFailed(record.getMessage())


@pytest.mark.asyncio
@RUNNERS
async def test_whatever_the_check_as_a_hook_ends_raises_the_hook_is_counted_out(guard, parallel):
    """The check as a hook's turn ends logs the first finding, and a log
    handler can raise there. The hook is counted out before that check, so
    the count still returns to zero."""
    changed, hold = asyncio.Event(), asyncio.Event()
    event = _event(parallel)
    writer = _Fn("W", lambda view: _change_then_end(view, "cancelled", changed, hold), event=event)
    handler, log = _FailingHandler(), logging.getLogger("kestrel_sovereign.hooks.manager")
    log.addHandler(handler)
    try:
        task = asyncio.create_task(_run(_manager(guard, writer), parallel))
        await changed.wait()
        task.cancel()
        with pytest.raises((_HandlerFailed, asyncio.CancelledError)):
            await task
    finally:
        log.removeHandler(handler)

    assert guard._running == 0


# --- What an instance class swap does -------------------------------------------


class _Other(HookInput):
    """An unrelated class a hook could give its own view."""


@pytest.mark.asyncio
@RUNNERS
async def test_a_hook_that_swaps_its_own_views_class_is_denied_and_nothing_latches(guard, parallel):
    """``view.__class__ = Other`` changes one view, not a class: that hook is
    denied as an identity change, and later calls run."""
    async def swap(view):
        view.__class__ = _Other
        return HookOutput.allow()

    event = _event(parallel)
    first = await _run(_manager(guard, _Fn("swapper", swap, event=event, priority=10)), parallel)
    reader = _Fn("reader", lambda input: _allow(), event=event)
    later = await _run(_manager(guard, reader), parallel)

    assert first[0].permission_decision is PermissionDecision.DENY
    assert "identity changed during governance" in first[0].permission_reason
    assert deciding_hook(first[0]) == "swapper"
    assert later[0].permission_decision is PermissionDecision.ALLOW
    assert reader.calls == 1


# --- Wiring -------------------------------------------------------------------


def test_every_manager_shares_the_process_guard():
    assert HooksManager()._view_class_guard is manager_module._VIEW_CLASS_GUARD
    assert HooksManager()._view_class_guard is HooksManager()._view_class_guard


@dataclasses.dataclass
class _StoredAnnotations:
    """Defined under ``from __future__ import annotations``, so Python stores
    its annotations directly and, on 3.14, has no annotation function yet."""

    task: str = ""


@dataclasses.dataclass
class _StoredAnnotationsView(_StoredAnnotations):
    result: str = ""


@pytest.mark.skipif(sys.version_info < (3, 14),
                    reason="Python 3.14 is the first to add __annotate_func__ to a class "
                           "the first time its __annotate__ is read")
def test_reading_annotations_of_a_class_that_stores_them_directly_is_not_a_difference():
    """The SDK could define ``HookInput`` under the future import. On 3.14,
    the first read of ``__annotate__`` on such a class adds an entry to it,
    so the guard reads it before it records."""
    import annotationlib

    guard = _ViewClassGuard(_StoredAnnotationsView)
    for cls in (_StoredAnnotationsView, _StoredAnnotations):
        cls.__annotate__  # noqa: B018 -- the read is what is under test
        for form in annotationlib.Format:
            if form is not annotationlib.Format.VALUE_WITH_FAKE_GLOBALS:
                annotationlib.get_annotations(cls, format=form)
        inspect.get_annotations(cls)

    assert guard.finding() is None


def test_the_process_guard_records_the_whole_view_class_and_latches_for_every_manager():
    """In a fresh process: copying, pickling and reading annotations change
    nothing; a hook's change on one manager denies the next call on another
    manager, after the class is put back."""
    script = textwrap.dedent('''
        import asyncio, copy, json, pickle, sys, typing
        from kestrel_sdk.hooks.base import Hook, HookEvent, HookInput, HookOutput
        from kestrel_sovereign.hooks.manager import HooksManager, _HookView

        class Fn(Hook):
            def __init__(self, name, run):
                super().__init__(name=name, events=[HookEvent.PRE_TOOL_USE], priority=50)
                self.run = run
            async def execute(self, input):
                return await self.run(input)

        async def allow(view):
            return HookOutput.allow()

        async def change(view):
            type(view).added_by_a_hook = True
            return HookOutput.allow()

        def call():
            return HookInput(session_id="s", hook_event_name="PreToolUse", tool_name="t",
                             tool_input={"a": 1})

        async def main():
            view = _HookView.build({"session_id": "s", "hook_event_name": "PreToolUse"})
            copy.copy(view); copy.deepcopy(view); pickle.loads(pickle.dumps(view))
            copy.deepcopy(call()); typing.get_type_hints(_HookView); _HookView.__annotations__
            if sys.version_info >= (3, 14):
                import annotationlib
                for cls in _HookView.__mro__[:-1]:
                    cls.__annotate__
                    annotationlib.get_annotations(cls, format=annotationlib.Format.STRING)
            one, two = HooksManager(), HooksManager()
            one.register(Fn("reader", allow))
            two.register(Fn("reader", allow))
            before = (await one.execute_hooks(HookEvent.PRE_TOOL_USE, call())).permission_decision.value
            one.register(Fn("changer", change))
            changed = (await one.execute_hooks(HookEvent.PRE_TOOL_USE, call())).permission_decision.value
            del _HookView.added_by_a_hook
            after = (await two.execute_hooks(HookEvent.PRE_TOOL_USE, call())).permission_decision.value
            print(json.dumps([before, changed, after]))

        asyncio.run(main())
    ''')
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                            timeout=120, cwd=Path(__file__).resolve().parents[2], check=False)

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == ["allow", "deny", "deny"]
