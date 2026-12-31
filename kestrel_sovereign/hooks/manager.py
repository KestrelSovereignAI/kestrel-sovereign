"""
Kestrel Hooks Manager - Central registration and execution.

The HooksManager coordinates hook registration and execution, ensuring
hooks are called in priority order with proper timeout handling.
"""

import asyncio
import logging
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, fields, replace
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


class _NativePostHookInput(HookInput):
    """Separate identity/params while preserving the shared post-result slot.

    Result replacement is the existing parallel post-hook contract. Sharing
    that slot also prevents a later no-op observer from restoring an older
    payload after another observer withheld it.
    """

    @classmethod
    def from_input(cls, original):
        values = {item.name: getattr(original, item.name)
                  for item in fields(HookInput) if item.init}
        values['tool_input'] = deepcopy(original.tool_input)
        view = cls(**values)
        view._response_owner = original
        view.__dict__.pop('_detached_response', None)
        return view

    @property
    def tool_response(self):
        owner = self.__dict__.get('_response_owner')
        return owner.tool_response if owner is not None else self.__dict__.get('_detached_response')

    @tool_response.setter
    def tool_response(self, value):
        owner = self.__dict__.get('_response_owner')
        if owner is None:
            self._detached_response = value
        else:
            owner.tool_response = value


class _CallIdentity:
    """Hold a call's identity fixed while governance hooks run (#4847).

    A call's identity is its ``tool_name`` and ``feature_name`` and, for a
    native action, its content-free action context. It is recorded before
    the first hook and compared after each one, and a change denies the
    call. Permission lookups, approvals and audit rows are keyed on that
    identity, while the call that runs is the one its caller dispatched, so
    no hook may change which call is being governed.

    A native action's hooks each get a detached copy of the input, pinned
    to the recorded identity. Every other call's hooks share the caller's
    own input, as they always have; a change to it is caught after the hook
    that made it, and the denial puts the recorded identity back.
    """

    def __init__(self, input):
        self.context = (NativeActionContext(**input.native_action.to_dict())
                        if input.native_action is not None else None)
        self.tool, self.feature = input.tool_name, input.feature_name
        self.pinned = None

    def pin(self, input):
        if self.context is None:
            input.native_action = None
        else:
            self.pinned = NativeActionContext(**self.context.to_dict())
            input.native_action = self.pinned
            input.tool_name, input.feature_name = self.tool, self.feature

    def prepare(self, input, *, share_response=False):
        if self.context is not None and share_response:
            return _NativePostHookInput.from_input(input)
        return (replace(input, tool_input=deepcopy(input.tool_input))
                if self.context is not None else input)

    def accept_parameters(self, input, hook_input):
        if self.context is not None:
            input.tool_input = deepcopy(hook_input.tool_input)

    def changed(self, input):
        # By exact type as well as value, as the context fields are: a str
        # subclass can claim to equal any name.
        if any(type(value) is not type(recorded) or value != recorded
               for value, recorded in ((input.tool_name, self.tool),
                                       (input.feature_name, self.feature))):
            return True
        if self.context is None:
            return input.native_action is not None
        return (input.native_action is not self.pinned
                or any(type(getattr(self.pinned, key)) is not type(value)
                       or getattr(self.pinned, key) != value
                       for key, value in self.context.to_dict().items()))

    def deny(self, input, hook):
        native = self.context is not None or input.native_action is not None
        input.tool_name, input.feature_name = self.tool, self.feature
        self.pin(input)
        output = HookOutput.deny(
            'Native action identity changed during governance' if native
            else 'Call identity changed during governance'
        )
        setattr(output, DECIDING_HOOK_ATTRIBUTE, hook.name)
        return output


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

    def __init__(self):
        """Initialize the hooks manager with empty hook registry."""
        self._hooks: Dict[HookEvent, List[Hook]] = {e: [] for e in HookEvent}
        self._lock = asyncio.Lock()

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
        """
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
        """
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
        """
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
        """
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

        if not matching_hooks:
            return HookOutput.allow()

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

        identity = _CallIdentity(input)

        for hook in matching_hooks:
            hook_input = identity.prepare(input)
            identity.pin(hook_input)
            try:
                output = await _execute_hook(event, hook, hook_input)

                identity.accept_parameters(input, hook_input)
                if identity.changed(hook_input):
                    return identity.deny(input, hook)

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
                    input.tool_input = updated_input
                    accumulated_updated_input = updated_input
                    # POST_RESPONSE hooks rewrite the response text rather
                    # than tool args; keep ``input.response_text`` in sync so
                    # a subsequent hook in the chain audits the rewritten text.
                    if "response_text" in updated_input:
                        input.response_text = updated_input["response_text"]

            except asyncio.TimeoutError as error:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )
                if is_execution_control_error(error):
                    raise
                identity.accept_parameters(input, hook_input)
                if identity.changed(hook_input):
                    return identity.deny(input, hook)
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
                identity.accept_parameters(input, hook_input)
                if identity.changed(hook_input):
                    return identity.deny(input, hook)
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

        result = HookOutput.allow()
        if identity.context is not None:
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
            List of HookOutput from all executed hooks
        """
        # Snapshot matching hooks under lock
        async with self._lock:
            matching_hooks = self._get_matching_hooks(event, input.tool_name)

        if not matching_hooks:
            return []

        # A physical observer gets its own identity slot. It cannot replace
        # another observer's context while the parallel group is awaiting.
        # Every slot is recorded before the first observer runs: a call's
        # observers share its input, so a slot recorded later could take an
        # identity another observer had already changed (#4847). For the
        # same reason a change is denied, and undone, by the first observer
        # whose check sees it, which need not be the observer that made it.
        identities = [_CallIdentity(input) for _ in matching_hooks]

        async def execute_with_timeout(hook: Hook, identity: _CallIdentity) -> Optional[HookOutput]:
            hook_input = identity.prepare(input, share_response=True)
            identity.pin(hook_input)
            try:
                output = await _execute_hook(event, hook, hook_input)
                if identity.changed(hook_input):
                    return identity.deny(hook_input, hook)
                if require_complete and not isinstance(output, HookOutput):
                    raise TypeError("Required hook returned no valid output")
                return output
            except asyncio.TimeoutError as error:
                from kestrel_sovereign.execution_custody import (
                    is_execution_control_error,
                )
                if is_execution_control_error(error):
                    raise
                if identity.changed(hook_input):
                    return identity.deny(hook_input, hook)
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
                if identity.changed(hook_input):
                    return identity.deny(hook_input, hook)
                logger.error(f"Hook '{hook.name}' failed (parallel): {e}")
                if require_complete or _hook_is_enforcing(hook):
                    return _deny_for_failed_hook(hook, "raised " + type(e).__name__, [], None)
                return None

        from kestrel_sovereign._async_ownership import gather_owned
        results = await gather_owned(
            execute_with_timeout(hook, identity) for hook, identity in zip(matching_hooks, identities)
        )
        return [r for r in results if r is not None]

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
