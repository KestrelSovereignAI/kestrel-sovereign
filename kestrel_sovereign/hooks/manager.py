"""
Kestrel Hooks Manager - Central registration and execution.

The HooksManager coordinates hook registration and execution, ensuring
hooks are called in priority order with proper timeout handling.
"""

import asyncio
import logging
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from copy import copy, deepcopy
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Optional

from kestrel_sdk.hooks.base import (
    Hook,
    HookEvent,
    HookInput,
    HookOutput,
    PermissionDecision,
)
from kestrel_sdk.tools import NativeActionContext

logger = logging.getLogger(__name__)


@dataclass
class FailedHookDenial(HookOutput):
    """A DENY the manager produced because an enforcing hook FAILED.

    The hook raised or timed out, so it decided nothing; the manager denied by
    fail-closed policy (#1723). To every caller that only reads the decision
    this is an ordinary DENY. A caller that must not treat an infrastructure
    failure as a policy verdict, such as the scheduler, which pauses a schedule
    on a policy deny, can tell the two apart by this type (#3749). Only
    :func:`_deny_for_failed_hook` constructs it.
    """

    failed_hook: str = ""


#: The attribute naming the hook whose blocking decision ended a chain (#3873).
#: ``HookOutput`` is an SDK type with no field for it, so the manager records
#: it on the output the deciding hook returned, as it already records the
#: chain's accumulated warnings there. Read it with :func:`deciding_hook`.
DECIDING_HOOK_ATTRIBUTE = "deciding_hook"


#: The ``HookInput`` fields a call's hooks share by reference with the caller:
#: the arguments and the result, so the changes hooks make to them reach the
#: caller, as they always have. Every other field, including any the SDK adds
#: later, is fixed: each hook gets its own copy, built from the manager's
#: record of the call, and a hook that changes its copy is denied (#4847).
SHARED_HOOK_INPUT_FIELDS = frozenset({"tool_input", "tool_response"})

_ABSENT = object()

#: ``id`` of the caller's input the innermost running chain governs (#4821).
_governed_call: ContextVar[int | None] = ContextVar("governed_call", default=None)


@contextmanager
def governing_call(input):
    """Mark ``input`` as the call the running chain governs, while it runs.

    Every chain the manager runs is marked, nested chains included, and the
    outer mark is back when an inner chain ends. Only the input's ``id`` is
    kept, never the input: no hook is handed the caller's input (#4847). A
    call site that holds state for its own call's chain, such as a dispatch
    approval's call check (#4821), compares this with the ``id`` of the input
    it opened that state for, so a chain run for another call in the same
    task, through any site, does not see that state.
    """
    token = _governed_call.set(id(input))
    try:
        yield
    finally:
        _governed_call.reset(token)


def governed_call_id() -> int | None:
    """The ``id`` of the caller's input the running chain governs, if any."""
    return _governed_call.get()


def _fixed_hook_input_fields() -> tuple:
    """Every ``HookInput`` field a hook may not change, but the native action.

    The native action context is fixed too; :class:`_CallRecord` keeps and
    compares it as it always has.
    """
    return tuple(item.name for item in fields(HookInput)
                 if item.init and item.name not in SHARED_HOOK_INPUT_FIELDS
                 and item.name != "native_action")


def _same(value: Any, recorded: Any) -> bool:
    """Exact types and equal values, all the way through lists and dicts.

    By exact type as well as value, as a native action's context fields are
    compared: a ``str`` subclass can claim to equal anything. A view's values
    are copies of the record, so an unchanged view always matches, in order.
    A copy of an immutable value is the record's own object, so the same
    object matches even when it never equals itself, as ``NaN`` in a tool's
    JSON arguments does not.
    """
    if type(value) is not type(recorded):
        return False
    if type(recorded) is dict:
        return len(value) == len(recorded) and all(
            _same(key, recorded_key) and _same(item, recorded_item)
            for (key, item), (recorded_key, recorded_item)
            in zip(value.items(), recorded.items()))
    if type(recorded) in (list, tuple):
        return len(value) == len(recorded) and all(map(_same, value, recorded))
    return value is recorded or value == recorded


def _view_slot(name: str) -> property:
    """A view's ``name``: its owner's when the view shares it, else its own."""
    own = f"_own_{name}"

    def read(view):
        state = view.__dict__
        if name in state.get("_shared", ()):
            return getattr(state["_owner"], name)
        return state.get(own)

    def write(view, value):
        state = view.__dict__
        if name in state.get("_shared", ()):
            setattr(state["_owner"], name, value)
        else:
            state[own] = value

    return property(read, write)


class _HookView(HookInput):
    """One hook's own view of a call (#4847).

    Built from the manager's record of the call, never from the caller's input
    or another hook's view. Its fixed fields are its own copies: a hook that
    changes one changes only this view, and is denied. Its shared slots read
    and write through an owner: for an ordinary call, the run's
    :class:`_SharedSlots`; for a native action's post-result slot, the
    caller's input, as before (#4848 item 4). Sharing the result slot is the
    parallel post-hook contract, and it stops a later no-op observer from
    restoring an older payload after another observer withheld it.

    ``dataclasses.replace`` on a view gives a detached copy whose slots are
    its own, which is the SDK's dataclass copy contract.
    """

    tool_input = _view_slot("tool_input")
    tool_response = _view_slot("tool_response")

    @classmethod
    def build(cls, values, *, owner=None, shared=frozenset()):
        view = cls(**values)
        state = view.__dict__
        state["_owner"], state["_shared"] = owner, frozenset(shared)
        for name in shared:
            state.pop(f"_own_{name}", None)
        return view


#: Where a check that is not about one hook's run found a difference.
BEFORE_A_VIEW = "before a view was issued"
AS_THE_RUN_ENDS = "as the manager finished the run"


class _HookRun:
    """One hook's run, as the view-class guard counts it.

    ``name`` is the hook's name as it was when the run started. A finding
    names the hook by it, and never reads the hook again: the hook's own code
    may change its name, or make reading it raise, once it has run.
    """

    __slots__ = ("name", "running_before", "started")

    def __init__(self, name: str, running_before: int, started: int):
        self.name = name
        self.running_before = running_before
        self.started = started


class _ViewClassGuard:
    """Every class a hook's view is made of, as it was at import, and a latch.

    A view's own fields are compared after each hook, but its class is shared
    by every view in the process: one assignment on ``type(view)`` changes
    what every later hook reads, on every call (rv-4849-3). So the guard
    records, for each class in the view's MRO but ``object``, its bases and
    every entry of its ``vars()``, whatever the entry is. A later check finds
    a difference when an entry was added, removed or replaced by another
    object, or the bases were replaced. Nothing is listed by name.

    The first difference latches. Every later check reports it, for every
    manager in the process, until the process restarts. Putting the class
    back does not clear it, or a hook could change the class, act, and
    restore it.

    The finding names a hook only when that hook ran alone: no other hook was
    running when it started or started while it ran, in any call on any
    manager. Otherwise any of them could have made the change, so the finding
    says how many ran alongside it and names none as deciding. The count is
    of hooks, not of code: code an earlier hook left to run later, such as a
    callback it scheduled with ``loop.call_soon`` or a task it started, is
    not counted. A change that code makes while a later hook runs alone is
    found after that later hook, which is then named, though it did not make
    the change.

    Python adds some entries to a class the first time they are used: the
    annotations of a class without its own, Python 3.14's annotation function
    and cache (``__annotate__`` on a class whose annotations are stored
    directly, as ``from __future__ import annotations`` makes them), and
    ``copyreg``'s ``__slotnames__`` on the first copy or pickle of an
    instance. The guard uses all of them before it records, so a hook that
    copies its view, or code that reads annotations, is not a difference.
    """

    def __init__(self, view_class: type):
        classes = tuple(cls for cls in view_class.__mro__ if cls is not object)
        for cls in classes:
            _ = cls.__annotations__
            getattr(cls, "__annotate__", None)
            copy(cls.__new__(cls))
        self._recorded = tuple((cls, cls.__bases__, dict(vars(cls))) for cls in classes)
        self._finding: Optional[str] = None
        self._attributed: Optional[_HookRun] = None
        self._running = 0
        self._started = 0

    def start(self, hook: Hook) -> _HookRun:
        """Count ``hook`` as running from now until :meth:`stop`, under the
        name it has now."""
        name = hook.name
        self._started += 1
        run = _HookRun(name, self._running, self._started)
        self._running += 1
        return run

    def stop(self) -> None:
        """A run :meth:`start` counted has ended."""
        self._running -= 1

    def _alongside(self, run: _HookRun) -> int:
        """How many other hooks were running at some point while ``run`` ran.
        Code a hook left to run later is not a hook, and is not counted."""
        return run.running_before + self._started - run.started

    def _difference(self) -> Optional[str]:
        for cls, bases, entries in self._recorded:
            name = cls.__qualname__
            if len(cls.__bases__) != len(bases) or any(
                    now is not then for now, then in zip(cls.__bases__, bases)):
                return f"the bases of {name} were replaced"
            current = vars(cls)
            if len(current) != len(entries):
                return f"{name} gained or lost an attribute"
            for key, value in entries.items():
                if current.get(key, _ABSENT) is not value:
                    return f"{name}.{key} was replaced or removed"
        return None

    def finding(self, run: Optional[_HookRun] = None, *,
                at: str = BEFORE_A_VIEW) -> Optional[str]:
        """``None`` while every class is as recorded; after any difference,
        the first one found, and where. ``run`` is the hook whose run just
        ended, or ``None`` for a check ``at`` another point."""
        if self._finding is None:
            difference = self._difference()
            if difference is None:
                return None
            if run is None:
                self._finding = (f"{difference}, found {at}, so it cannot be "
                                 f"attributed to a hook")
            elif (alongside := self._alongside(run)) == 0:
                self._finding = f"{difference}, found after hook '{run.name}' ran"
                self._attributed = run
            else:
                others = f"{alongside} other hook{'s' if alongside != 1 else ''}"
                self._finding = (f"{difference}, found at the check after hook "
                                 f"'{run.name}', which ran alongside {others}, "
                                 f"so it cannot be attributed to one hook")
            logger.critical(
                "A hook view's class changed: %s. Every governed call in this process "
                "is denied until it restarts.", self._finding,
            )
        return self._finding

    def attributed_to(self, run: Optional[_HookRun]) -> bool:
        """Whether the first difference was found after ``run``, run alone."""
        return run is not None and self._attributed is run


#: The process's guard, recorded when this module is imported. Every manager
#: shares it, so a difference one manager finds denies every manager's calls.
_VIEW_CLASS_GUARD = _ViewClassGuard(_HookView)


class _SharedSlots:
    """The argument and result slots an ordinary call's hooks share (#4847).

    Each hook's view reads and writes them here rather than on the caller's
    input, which no hook is handed. The caller's input gets them back when
    governance ends, on every way out.
    """

    __slots__ = tuple(sorted(SHARED_HOOK_INPUT_FIELDS))

    def __init__(self, input):
        for name in self.__slots__:
            setattr(self, name, getattr(input, name))

    def deliver(self, input):
        for name in self.__slots__:
            setattr(input, name, getattr(self, name))


class _CallRecord:
    """The manager's record of a call while its governance hooks run (#4847).

    Recorded from the caller's input before the first hook, by value. It is
    the only source of the call's fixed fields: every hook's view is built
    from it and compared with it after the hook, and the caller's input is
    never handed to a hook. Permission lookups, approvals and audit rows are
    keyed on these fields while the call that runs is the one its caller
    dispatched, so no hook may change what another hook, the manager or a
    later reader sees in them.

    For a native action it also holds the content-free action context, pinned
    afresh on each view, and the action's parameters stay detached per hook
    and are accepted back after it, as before.
    """

    def __init__(self, input):
        self.context = (NativeActionContext(**input.native_action.to_dict())
                        if input.native_action is not None else None)
        self.values = {name: deepcopy(getattr(input, name))
                       for name in _fixed_hook_input_fields()}
        self.slots = _SharedSlots(input) if self.context is None else None

    def issue(self, input, *, share_response=False):
        """A new view for one hook, and the native context pinned on it."""
        values = deepcopy(self.values)
        if self.context is None:
            values.update(native_action=None, tool_input=None, tool_response=None)
            view = _HookView.build(values, owner=self.slots,
                                   shared=SHARED_HOOK_INPUT_FIELDS)
            return view, None
        pinned = NativeActionContext(**self.context.to_dict())
        values.update(native_action=pinned, tool_input=deepcopy(input.tool_input),
                      tool_response=input.tool_response)
        if share_response:
            return _HookView.build(values, owner=input, shared={"tool_response"}), pinned
        return _HookView.build(values), pinned

    def accept_parameters(self, input, view):
        if self.context is not None:
            input.tool_input = deepcopy(view.tool_input)

    def rewrite(self, event, input, updated_input):
        """Apply a hook's MODIFY: the caller's input and later hooks see it.

        A POST_RESPONSE hook rewrites the response text rather than tool
        arguments, so the record takes the rewritten text too, and a later
        hook in the chain audits it (#2033). This is the only way a fixed
        field changes, and only the manager makes it. On any other event
        ``response_text`` in the new arguments is just an argument.
        """
        input.tool_input = updated_input
        if self.slots is not None:
            self.slots.tool_input = updated_input
        if event is HookEvent.POST_RESPONSE and "response_text" in updated_input:
            input.response_text = updated_input["response_text"]
            self.values["response_text"] = deepcopy(updated_input["response_text"])

    def deliver(self, input):
        """Give the caller's input the shared slots' final values."""
        if self.slots is not None:
            self.slots.deliver(input)

    def changed(self, view, pinned):
        """Whether the hook that held ``view`` changed a fixed field on it."""
        if type(view) is not _HookView or type(view.__dict__) is not dict:
            return True
        state = view.__dict__
        if not all(_same(state.get(name, _ABSENT), recorded)
                   for name, recorded in self.values.items()):
            return True
        native = state.get("native_action")
        if self.context is None:
            return native is not None
        return (native is not pinned or type(native) is not type(self.context)
                or any(type(getattr(pinned, key)) is not type(value)
                       or getattr(pinned, key) != value
                       for key, value in self.context.to_dict().items()))

    def deny(self, view, hook):
        injected = (type(view) is _HookView and type(view.__dict__) is dict
                    and view.__dict__.get("native_action") is not None)
        output = HookOutput.deny(
            'Native action identity changed during governance'
            if self.context is not None or injected
            else 'Call identity changed during governance'
        )
        setattr(output, DECIDING_HOOK_ATTRIBUTE, hook.name)
        return output


def _denies(output: Any) -> bool:
    """Whether ``output`` is a DENY: a run that ends with one needs no other."""
    return isinstance(output, HookOutput) and output.permission_decision is PermissionDecision.DENY


def deciding_hook(output: Any) -> Optional[str]:
    """The name of the hook that blocked ``output``'s chain, if known.

    ``None`` for an output no chain decided (such as a caller's double), and
    for a :class:`FailedHookDenial`: a hook that failed decided nothing.
    """
    name = getattr(output, DECIDING_HOOK_ATTRIBUTE, None)
    return name if isinstance(name, str) and name else None


def _hook_is_enforcing(hook) -> bool:
    """Whether a hook must FAIL CLOSED (deny) if it errors/times out.

    A deny-capable / blocking hook silently converted to "allow" on failure is
    the fail-open bug (#1723). A hook is enforcing if it opts in via
    ``fail_closed=True`` or if it blocks on human approval
    (``awaits_user_input``) — a crashed approval means we never got approval, so
    the safe resolution is deny. Plain advisory hooks (warnings, telemetry)
    are NOT enforcing and are skipped on failure as before.
    """
    return bool(
        getattr(hook, "fail_closed", False)
        or getattr(hook, "awaits_user_input", False)
    )


def _deny_for_failed_hook(hook, reason, accumulated_warnings, max_warning_severity):
    """Build a DENY HookOutput for an enforcing hook that failed (fail closed)."""
    name = getattr(hook, "name", "?")
    out = FailedHookDenial.deny(
        f"Enforcing hook '{name}' failed ({reason}); "
        f"denying by fail-closed policy."
    )
    out.failed_hook = name
    if accumulated_warnings:
        out.warning_message = " | ".join(accumulated_warnings)
        out.warning_severity = max_warning_severity
    return out


async def _execute_hook(event: HookEvent, hook: Hook, hook_input: HookInput) -> HookOutput:
    """Run one subscriber on its original task, preserving any native denial."""
    scope = nullcontext()
    if event is HookEvent.STOP:
        from kestrel_sovereign.agent.invocation import current_invocation_id, invocation_scope

        # The answer has already been saved. A subscriber's tools must neither
        # re-arm its cancelled-batch marker nor acknowledge an outstanding one.
        # Retain identity and provenance, with a fresh checkpoint per subscriber.
        invocation_id = current_invocation_id()
        if invocation_id is not None:
            scope = invocation_scope(invocation_id)
    with scope:
        # Human approvals own their lifetime. asyncio.timeout keeps every
        # other hook on this task, including its original cancellation receipt.
        if getattr(hook, "awaits_user_input", False):
            return await hook.execute(hook_input)
        async with asyncio.timeout(hook.timeout):
            return await hook.execute(hook_input)


class HooksManager:
    """
    Central manager for hook registration and execution.

    Features:
    - Priority-based execution order (lower priority = earlier execution)
    - Per-hook timeout handling
    - Tool name regex matching
    - Chain interruption on DENY, ASK, or an explicit stop

    Example:
        manager = HooksManager()
        manager.register(SecurityHook())
        manager.register(LoggingHook())

        # Execute pre-tool hooks
        result = await manager.execute_hooks(
            HookEvent.PRE_TOOL_USE,
            HookInput(
                session_id="session123",
                hook_event_name="PreToolUse",
                tool_name="web_search",
                tool_input={"query": "weather"}
            )
        )

        if not result.continue_execution:
            # Hook blocked execution
            logger.warning(f"Blocked: {result.stop_reason}")
    """

    def __init__(self, *, view_class_guard: Optional[_ViewClassGuard] = None):
        """Initialize the hooks manager with empty hook registry.

        ``view_class_guard`` is the process's guard unless given, so every
        manager shares its latch (rv-4849-3). Tests give each case its own.
        """
        self._hooks: Dict[HookEvent, List[Hook]] = {e: [] for e in HookEvent}
        self._lock = asyncio.Lock()
        self._view_class_guard = (
            _VIEW_CLASS_GUARD if view_class_guard is None else view_class_guard
        )

    def _view_class_denial(self, run: Optional[_HookRun] = None, *,
                           at: str = BEFORE_A_VIEW) -> Optional[HookOutput]:
        """A denial once any class a view is made of has differed from its
        record, in this process; ``None`` until then (rv-4849-3).

        ``run`` is the hook whose run just ended, or ``None`` for a check
        ``at`` another point. The denial names the deciding hook only when the
        difference was first found after that hook, run alone.
        """
        finding = self._view_class_guard.finding(run, at=at)
        if finding is None:
            return None
        logger.error(
            "Denying a governed call %s: %s",
            f"after hook '{run.name}' ran" if run is not None else at,
            finding,
        )
        output = HookOutput.deny(
            f"A hook view's class changed; every governed call is denied until "
            f"the process restarts ({finding})"
        )
        if self._view_class_guard.attributed_to(run):
            setattr(output, DECIDING_HOOK_ATTRIBUTE, run.name)
        return output

    def register(self, hook: Hook) -> None:
        """
        Register a hook for its specified events.

        Args:
            hook: The Hook instance to register

        Note:
            Hooks are automatically sorted by priority after registration.
            This is safe to call synchronously during setup. For registration
            during async request handling, use register_async() instead.
        """
        self._register_hook(hook)

    async def register_async(self, hook: Hook) -> None:
        """Register a hook with async lock protection (safe during request handling)."""
        async with self._lock:
            self._register_hook(hook)

    def _register_hook(self, hook: Hook) -> None:
        """Internal: add hook to registry."""
        for event in hook.events:
            if hook not in self._hooks[event]:
                self._hooks[event].append(hook)
                # Sort by priority (lower = earlier)
                self._hooks[event].sort(key=lambda h: h.priority)
                logger.info(
                    f"Registered hook '{hook.name}' for event {event.value} "
                    f"(priority {hook.priority})"
                )

    def unregister(self, hook: Hook) -> None:
        """
        Unregister a hook from all events.

        Args:
            hook: The Hook instance to unregister
        """
        for event in hook.events:
            if hook in self._hooks[event]:
                self._hooks[event].remove(hook)
                logger.info(f"Unregistered hook '{hook.name}' from event {event.value}")

    def unregister_by_name(self, name: str) -> bool:
        """
        Unregister a hook by its name.

        Args:
            name: The name of the hook to unregister

        Returns:
            True if a hook was found and removed, False otherwise
        """
        found = False
        for event in HookEvent:
            hooks_to_remove = [h for h in self._hooks[event] if h.name == name]
            for hook in hooks_to_remove:
                self._hooks[event].remove(hook)
                found = True
                logger.info(f"Unregistered hook '{name}' from event {event.value}")
        return found

    def get_hooks(self, event: HookEvent) -> List[Hook]:
        """
        Get all registered hooks for an event.

        Args:
            event: The hook event type

        Returns:
            List of hooks registered for the event (sorted by priority)
        """
        return list(self._hooks[event])

    def get_enabled_hooks(self, event: HookEvent) -> List[Hook]:
        """
        Get all enabled hooks for an event.

        Args:
            event: The hook event type

        Returns:
            List of enabled hooks (sorted by priority)
        """
        return [h for h in self._hooks[event] if h.enabled]

    def set_hook_enabled(self, name: str, enabled: bool) -> bool:
        """
        Enable or disable a hook by name.

        Args:
            name: The name of the hook
            enabled: Whether to enable or disable

        Returns:
            True if a hook was found, False otherwise
        """
        found = False
        for event in HookEvent:
            for hook in self._hooks[event]:
                if hook.name == name:
                    hook.enabled = enabled
                    found = True
                    logger.info(f"Hook '{name}' {'enabled' if enabled else 'disabled'}")
        return found

    async def execute_hooks(
        self,
        event: HookEvent,
        input: HookInput,
    ) -> HookOutput:
        """
        Execute matching hooks in priority order.

        Hooks are executed sequentially in priority order. The chain is
        interrupted if a hook returns DENY, ASK, or an explicit stop.

        Args:
            event: The hook event type
            input: HookInput containing context for the hooks

        Returns:
            HookOutput from the chain. Returns ALLOW if no hooks block.

        Note:
            - DENY, ASK, or an explicit stop returns immediately
            - MODIFY updates the input for subsequent hooks
            - Timeout causes the hook to be skipped with a warning
            - Exceptions cause the hook to be skipped with an error log
            - Once a view's class has differed from its record, a denial,
              before the caller's input is read (rv-4849-3)
        """
        denial = self._view_class_denial()
        if denial is not None:
            return denial
        # Snapshot matching hooks under lock to avoid race with register/unregister
        async with self._lock:
            matching_hooks = self._get_matching_hooks(event, input.tool_name)

        return await self._run_hook_chain(event, matching_hooks, input)

    async def execute_hooks_snapshot(
        self,
        event: HookEvent,
        input: HookInput,
        hooks: List[Hook],
        *,
        enforcement_overrides: Optional[Dict[int, bool]] = None,
    ) -> HookOutput:
        """Execute a CALLER-PINNED hook list, bypassing the live registry (#2674).

        ``execute_hooks`` resolves its hook set from ``self._hooks`` at call
        time, so a hook registered / enabled / disabled *between* turn start and
        completion changes the set that actually runs. The strict streaming
        audit cannot tolerate that drift: it decides whether to WITHHOLD every
        visible byte from the POST_RESPONSE hook set captured at TURN START
        (see ``agent/streaming.py``). Enforcement at completion must run exactly
        that captured set, or the buffering decision and the enforcement
        decision diverge:

        * a hook *enabled* mid-turn would DENY a turn that already streamed raw
          — the fail-open split (client saw the text, persistence stored a block
          message); and
        * a hook *disabled* mid-turn would let a buffered turn release WITHOUT
          any audit at all.

        So this runs ``hooks`` as given. It does NOT re-read the registry and
        does NOT re-filter by the hooks' *current* ``enabled`` flag — a hook
        disabled after the snapshot still audits this turn. Priority order and
        tool-name matching are still honored. Registration / enable / disable
        transitions take effect on the NEXT turn.

        ``enforcement_overrides`` (#2674 P0-1) is the per-hook, ``id(hook)``-keyed
        fail-closed verdict CAPTURED at turn start. The buffering decision was
        derived from those SAME captured booleans, so pinning them here keeps the
        withhold decision and the crash/timeout → DENY resolution in lockstep: a
        hook whose ``fail_closed`` / ``awaits_user_input`` flips AFTER the capture
        cannot make a buffered turn's failure silently resolve to ALLOW. Omitted
        (``None``) for live callers, which read the current flag as before.

        Once a view's class has differed from its record, a denial, before the
        caller's input is read (rv-4849-3).
        """
        denial = self._view_class_denial()
        if denial is not None:
            return denial
        matching = [
            h for h in sorted(hooks, key=lambda h: h.priority)
            if not input.tool_name or h.matches(input.tool_name)
        ]
        return await self._run_hook_chain(
            event, matching, input,
            enforcement_overrides=enforcement_overrides,
        )

    async def execute_post_response_observers(
        self,
        event: HookEvent,
        input: HookInput,
        hooks: List[Hook],
        *,
        enforcement_overrides: Optional[Dict[int, bool]] = None,
    ) -> HookOutput:
        """Run POST-GATE observer hooks over the ALREADY-REVIEWED response (#2674 finding 2).

        The second phase of the enforcing POST_RESPONSE pipeline. After the
        enforcing gate hook(s) have produced the reviewed release (or a sanitized
        block), the remaining advisory / observer hooks run here — but with one
        safety constraint the normal chain does not impose: they may NOT mutate
        the reviewed release. An observer that returns ``modify(updated_input=
        {"response_text": ...})`` after the gate approved the text would smuggle
        UNAUDITED bytes into the release; ``freeze_response_text=True`` drops that
        rewrite (and logs it) while still honoring the observer's warnings and its
        ability to DENY/ASK (a strictly MORE-restrictive outcome that re-blocks
        the release, which is always fail-safe).

        Observers are non-enforcing by construction (the caller partitions on
        the CAPTURED turn-start enforcement — see ``agent/streaming.py`` — not a
        live :func:`_hook_is_enforcing` read), so a timeout / crash skips the
        observer as before — it can never fail the turn closed. ``enforcement_
        overrides`` (#2674 P0-1) carries those captured booleans so an observer
        whose ``fail_closed`` flips to True mid-turn still SKIPS on crash rather
        than re-blocking an approved release off a live flag the turn's buffering
        never accounted for. Priority order and tool-name matching are honored;
        the set is caller-pinned (no live-registry read), matching
        :meth:`execute_hooks_snapshot`.

        Once a view's class has differed from its record, a denial, before the
        caller's input is read (rv-4849-3).
        """
        denial = self._view_class_denial()
        if denial is not None:
            return denial
        matching = [
            h for h in sorted(hooks, key=lambda h: h.priority)
            if not input.tool_name or h.matches(input.tool_name)
        ]
        return await self._run_hook_chain(
            event, matching, input, freeze_response_text=True,
            enforcement_overrides=enforcement_overrides,
        )

    async def _run_hook_chain(
        self,
        event: HookEvent,
        matching_hooks: List[Hook],
        input: HookInput,
        *,
        freeze_response_text: bool = False,
        enforcement_overrides: Optional[Dict[int, bool]] = None,
    ) -> HookOutput:
        """Run an already-resolved, priority-ordered hook list.

        Shared core of :meth:`execute_hooks` (live registry) and
        :meth:`execute_hooks_snapshot` (caller-pinned set) so both get identical
        DENY/ASK/stop short-circuiting, MODIFY propagation, warning accumulation, and
        fail-closed timeout/exception handling.

        ``freeze_response_text`` (#2674 finding 2) drives the post-gate observer
        phase: a hook's ``updated_input['response_text']`` rewrite is DROPPED
        (logged, never applied to the chained input nor carried on the returned
        output) so an unaudited observer cannot alter the gate-reviewed release.
        Every other behavior — DENY/ASK/stop short-circuit, warning accumulation,
        non-response_text ``updated_input`` propagation, fail handling — is
        unchanged.

        ``enforcement_overrides`` (#2674 P0-1) is an ``id(hook)`` → fail-closed
        boolean map CAPTURED at turn start. When present it is AUTHORITATIVE for
        the crash/timeout fail-closed decision below (see :func:`_resolve_
        enforcing`), so a caller-pinned run resolves failures exactly as the
        turn's buffering decision assumed — a hook that flips its ``fail_closed``
        / ``awaits_user_input`` mid-turn cannot desync the two. The runtime
        watchdog-bypass still reads the live ``awaits_user_input`` (whether the
        hook actually blocks on a human is a runtime property, and a captured-
        enforcing hook that crashes/times out still denies via the override).

        Each hook gets its own view of the call, built from the manager's
        record of it (#4847). The shared slots reach the caller's input on
        every way out, including cancellation and execution-control errors.

        Every caller checks the view's classes before it reads the caller's
        input (rv-4849-3). They are checked again when the run ends, before the
        shared slots reach the caller's input: once they have differed, the
        slots are not written through the changed class, and a run that would
        not otherwise be denied is denied. That includes a run no hook
        matched: choosing the hooks runs their own code (``enabled``,
        ``priority``, ``matches``) after the caller's check.
        """
        if not matching_hooks:
            denial = self._view_class_denial(at=AS_THE_RUN_ENDS)
            return denial if denial is not None else HookOutput.allow()

        record = _CallRecord(input)
        try:
            with governing_call(input):
                result = await self._run_recorded_chain(
                    event, matching_hooks, input, record,
                    freeze_response_text=freeze_response_text,
                    enforcement_overrides=enforcement_overrides,
                )
        finally:
            unchanged = self._view_class_guard.finding(at=AS_THE_RUN_ENDS) is None
            if unchanged:
                record.deliver(input)
        if not unchanged and not _denies(result):
            return self._view_class_denial(at=AS_THE_RUN_ENDS)
        return result

    async def _run_recorded_chain(
        self,
        event: HookEvent,
        matching_hooks: List[Hook],
        input: HookInput,
        record: _CallRecord,
        *,
        freeze_response_text: bool,
        enforcement_overrides: Optional[Dict[int, bool]],
    ) -> HookOutput:
        """The chain :meth:`_run_hook_chain` runs, with its record of the call."""
        def _resolve_enforcing(hook) -> bool:
            """Authoritative fail-closed verdict for THIS run. Prefers the
            caller-captured override (turn-start value) over a live read so a
            mid-turn ``fail_closed`` / ``awaits_user_input`` flip cannot change
            whether a crash/timeout denies (#2674 P0-1)."""
            if enforcement_overrides is not None:
                override = enforcement_overrides.get(id(hook))
                if override is not None:
                    return override
            return _hook_is_enforcing(hook)

        logger.debug(
            f"Executing {len(matching_hooks)} hooks for {event.value}"
            f"{f' (tool: {input.tool_name})' if input.tool_name else ''}"
        )

        accumulated_warnings: list[str] = []
        max_warning_severity: Optional[str] = None
        severity_order = {"info": 0, "warning": 1, "critical": 2}
        # Carry the most recent MODIFY rewrite so it round-trips to the
        # caller on the final ALLOW. Without this a POST_RESPONSE hook's
        # ``modify(updated_input={"response_text": ...})`` is applied to the
        # next hook's input but dropped from the returned output (#2033).
        accumulated_updated_input: Optional[Dict[str, Any]] = None

        from .decision_gate import evaluate_blocking_decision

        for hook in matching_hooks:
            denial = self._view_class_denial()
            if denial is not None:
                return denial
            hook_input, pinned = record.issue(input)
            run = self._view_class_guard.start(hook)
            try:
                output = await _execute_hook(event, hook, hook_input)

                denial = self._view_class_denial(run)
                if denial is not None:
                    return denial
                record.accept_parameters(input, hook_input)
                if record.changed(hook_input, pinned):
                    return record.deny(hook_input, hook)

                logger.debug(
                    f"Hook '{hook.name}' returned: "
                    f"decision={output.permission_decision}, "
                    f"continue={output.continue_execution}"
                )

                # Accumulate warnings (never short-circuit on warnings)
                if output.warning_message:
                    accumulated_warnings.append(output.warning_message)
                    sev = output.warning_severity or "warning"
                    if max_warning_severity is None or severity_order.get(sev, 1) > severity_order.get(max_warning_severity, 1):
                        max_warning_severity = sev
                    logger.warning(
                        f"Hook '{hook.name}' advisory [{sev}]: {output.warning_message}"
                    )

                # Preserve every shared blocking decision, including an
                # explicit stop without a separate permission decision.
                if evaluate_blocking_decision(output) is not None:
                    if accumulated_warnings:
                        output.warning_message = " | ".join(accumulated_warnings)
                        output.warning_severity = max_warning_severity
                    if isinstance(output, HookOutput):
                        setattr(output, DECIDING_HOOK_ATTRIBUTE, hook.name)
                    return output

                # MODIFY updates input for next hook.  Explicit
                # ``is not None`` so an empty-dict rewrite — a
                # legitimate decision from a redactor/constraint hook
                # clearing all sensitive fields — is honored rather
                # than silently dropped by truthiness fallback.
                if output.updated_input is not None:
                    updated_input = output.updated_input
                    # #2674 finding 2: in the post-gate observer phase, an
                    # observer must not rewrite the already-reviewed release —
                    # that would release UNAUDITED bytes. Strip ``response_text``
                    # from the rewrite (keep any other keys) and log the drop.
                    if (
                        freeze_response_text
                        and "response_text" in updated_input
                    ):
                        logger.warning(
                            "POST_RESPONSE observer '%s' attempted to rewrite the "
                            "gate-reviewed response_text; dropping the unaudited "
                            "rewrite (fail-closed observer contract).",
                            hook.name,
                        )
                        updated_input = {
                            k: v for k, v in updated_input.items()
                            if k != "response_text"
                        }
                    record.rewrite(event, input, updated_input)
                    accumulated_updated_input = updated_input

            except asyncio.TimeoutError as error:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )
                if is_execution_control_error(error):
                    raise
                denial = self._view_class_denial(run)
                if denial is not None:
                    return denial
                record.accept_parameters(input, hook_input)
                if record.changed(hook_input, pinned):
                    return record.deny(hook_input, hook)
                # FAIL CLOSED for enforcing hooks: a deny-capable hook that times
                # out must not silently become "allowed" — that turns a block
                # into a pass (#1723). Enforcement is the CAPTURED turn-start
                # verdict when the caller pinned one (#2674 P0-1). Advisory hooks
                # are still skipped.
                if _resolve_enforcing(hook):
                    logger.error(
                        f"Enforcing hook '{hook.name}' timed out after "
                        f"{hook.timeout}s — failing closed (deny)."
                    )
                    return _deny_for_failed_hook(
                        hook, f"timed out after {hook.timeout}s",
                        accumulated_warnings, max_warning_severity,
                    )
                logger.warning(
                    f"Hook '{hook.name}' timed out after {hook.timeout}s, skipping"
                )
                continue

            except Exception as e:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )
                if is_execution_control_error(e):
                    raise
                denial = self._view_class_denial(run)
                if denial is not None:
                    return denial
                record.accept_parameters(input, hook_input)
                if record.changed(hook_input, pinned):
                    return record.deny(hook_input, hook)
                # FAIL CLOSED for enforcing hooks: a crashed deny-capable hook
                # (e.g. an approval hook whose queue backend raised) must deny,
                # not allow (#1723). Enforcement is the CAPTURED turn-start
                # verdict when the caller pinned one (#2674 P0-1). Advisory hooks
                # are still skipped.
                if _resolve_enforcing(hook):
                    logger.error(
                        f"Enforcing hook '{hook.name}' raised ({e}) — failing closed (deny).",
                        exc_info=True,
                    )
                    return _deny_for_failed_hook(
                        hook, f"raised {type(e).__name__}: {e}",
                        accumulated_warnings, max_warning_severity,
                    )
                logger.error(f"Hook '{hook.name}' failed with error: {e}", exc_info=True)
                continue

            finally:
                # On every way the hook's turn ends, including cancellation and
                # execution-control errors, which the checks above re-raise past.
                # The count comes first, so nothing the check raises can leave
                # the hook counted as running for good.
                self._view_class_guard.stop()
                self._view_class_guard.finding(run)

        result = HookOutput.allow()
        if record.context is not None:
            result.updated_input = deepcopy(input.tool_input)
        elif accumulated_updated_input is not None:
            result.updated_input = accumulated_updated_input
        if accumulated_warnings:
            result.warning_message = " | ".join(accumulated_warnings)
            result.warning_severity = max_warning_severity
        return result

    async def execute_hooks_parallel(
        self,
        event: HookEvent,
        input: HookInput,
        *,
        require_complete: bool = False,
    ) -> List[HookOutput]:
        """
        Execute all matching hooks in parallel (for post-hooks).

        Unlike execute_hooks(), this runs all hooks concurrently and
        returns all outputs. This is useful for post-execution hooks
        that don't need to affect the execution flow.

        Args:
            event: The hook event type
            input: HookInput containing context for the hooks
            require_complete: Require a valid response from every matching hook;
                failures deny the dependent publication instead of disappearing.

        Returns:
            List of HookOutput from all executed hooks. Once a view's class
            has differed from its record, a single denial before the caller's
            input is read, whether or not any hook matches (rv-4849-3). When
            the difference is found as the run ends, the shared slots are not
            written to the caller's input through the changed class, and a
            denial is added unless an output already denies. A run no hook
            matched is checked as it ends too, and is then a single denial:
            choosing the hooks runs their own code (``enabled``, ``matches``)
            after the check at entry.
        """
        denial = self._view_class_denial()
        if denial is not None:
            return [denial]
        # Snapshot matching hooks under lock
        async with self._lock:
            matching_hooks = self._get_matching_hooks(event, input.tool_name)

        if not matching_hooks:
            denial = self._view_class_denial(at=AS_THE_RUN_ENDS)
            return [denial] if denial is not None else []

        # Each observer gets its own view, built from one record of the call
        # taken before the first observer runs. It cannot change another
        # observer's view or the record while the group is awaiting (#4847).
        record = _CallRecord(input)

        async def execute_with_timeout(hook: Hook) -> Optional[HookOutput]:
            denial = self._view_class_denial()
            if denial is not None:
                return denial
            hook_input, pinned = record.issue(input, share_response=True)
            run = self._view_class_guard.start(hook)
            try:
                output = await _execute_hook(event, hook, hook_input)
                denial = self._view_class_denial(run)
                if denial is not None:
                    return denial
                if record.changed(hook_input, pinned):
                    return record.deny(hook_input, hook)
                if require_complete and not isinstance(output, HookOutput):
                    raise TypeError("Required hook returned no valid output")
                return output
            except asyncio.TimeoutError as error:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )
                if is_execution_control_error(error):
                    raise
                denial = self._view_class_denial(run)
                if denial is not None:
                    return denial
                if record.changed(hook_input, pinned):
                    return record.deny(hook_input, hook)
                logger.warning(f"Hook '{hook.name}' timed out (parallel)")
                if require_complete or _hook_is_enforcing(hook):
                    return _deny_for_failed_hook(hook, "timed out", [], None)
                return None
            except Exception as e:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )
                if is_execution_control_error(e):
                    raise
                denial = self._view_class_denial(run)
                if denial is not None:
                    return denial
                if record.changed(hook_input, pinned):
                    return record.deny(hook_input, hook)
                logger.error(f"Hook '{hook.name}' failed (parallel): {e}")
                if require_complete or _hook_is_enforcing(hook):
                    return _deny_for_failed_hook(hook, "raised " + type(e).__name__, [], None)
                return None
            finally:
                # On every way the hook's turn ends, including cancellation and
                # execution-control errors, which the checks above re-raise past.
                # The count comes first, so nothing the check raises can leave
                # the hook counted as running for good.
                self._view_class_guard.stop()
                self._view_class_guard.finding(run)

        from kestrel_sovereign._async_ownership import gather_owned
        try:
            with governing_call(input):
                results = await gather_owned(execute_with_timeout(hook) for hook in matching_hooks)
        finally:
            # On every way out, including cancellation (#4847), but never
            # through a class that has differed from its record (rv-4849-3).
            unchanged = self._view_class_guard.finding(at=AS_THE_RUN_ENDS) is None
            if unchanged:
                record.deliver(input)
        outputs = [r for r in results if r is not None]
        if not unchanged and not any(_denies(output) for output in outputs):
            outputs.append(self._view_class_denial(at=AS_THE_RUN_ENDS))
        return outputs

    def _get_matching_hooks(
        self,
        event: HookEvent,
        tool_name: Optional[str]
    ) -> List[Hook]:
        """
        Get hooks that match the event and optionally the tool name.

        Args:
            event: The hook event type
            tool_name: Optional tool name to match against

        Returns:
            List of matching enabled hooks (sorted by priority)
        """
        return [
            h for h in self._hooks[event]
            if h.enabled and (not tool_name or h.matches(tool_name))
        ]

    def __repr__(self) -> str:
        hook_counts = {e.value: len(self._hooks[e]) for e in HookEvent}
        counts_str = ", ".join(f"{k}={v}" for k, v in hook_counts.items() if v > 0)
        return f"HooksManager({counts_str or 'empty'})"
