"""Shared PRE-hook decision gate.

Every dispatch surface that fires a blocking hook (``PRE_TOOL_USE``,
``PRE_SUBAGENT_CALL``, ``USER_PROMPT_SUBMIT``) must honor the SAME
contract: a ``DENY`` decision blocks, and — just as importantly — an
``ASK`` decision *also* blocks (it routes the call to an approval queue;
the tool MUST NOT run until that approval lands). ``continue_execution=
False`` is treated as blocking too, even when no explicit
``permission_decision`` was set.

Historically this logic was open-coded at each call site, and several
sites honored ``DENY`` but silently fell through on ``ASK`` (fail-OPEN —
kestrel-sovereign #2107 / F038, F245). This module extracts the one
``decision -> blocking envelope`` helper so the contract cannot drift
apart again: chat, subagent, and scheduler dispatch all route through
:func:`evaluate_blocking_decision`.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from kestrel_sdk.hooks.base import PermissionDecision

from kestrel_sovereign.hooks.manager import FailedHookDenial, deciding_hook

if TYPE_CHECKING:
    from kestrel_sovereign.constitution.grants import GrantResolution

__all__ = [
    "ApprovalAuditEvidence", "BlockedDecision", "DispatchApproval", "begin_host_approval",
    "decided_tool_input", "dispatch_approval_refusal", "evaluate_blocking_decision",
    "feature_dispatch_scope", "grant_dispatch_approval", "host_approval_scope",
    "same_arguments", "security_call_names", "take_dispatch_approval", "take_host_approval",
]


@dataclass
class ApprovalAuditEvidence:
    """A committed decision in one agent's security audit."""
    row_id: int | None = None
    grant: GrantResolution | None = None


@dataclass
class _HostApprovalTrace:
    active: bool = True
    queue: object | None = None
    tool: str | None = None
    decision: ApprovalAuditEvidence | None = None


_host_approval: ContextVar[_HostApprovalTrace | None] = ContextVar("host_tool_approval_audit", default=None)


@asynccontextmanager
async def host_approval_scope():
    """Keep an outer hook decision with its own dispatch across child task boundaries."""
    trace = _HostApprovalTrace()
    token = _host_approval.set(trace)
    try:
        yield
    finally:
        trace.active = False
        _host_approval.reset(token)


def begin_host_approval(queue, tool_name: str) -> ApprovalAuditEvidence | None:
    trace = _host_approval.get()
    if trace is None or not trace.active:
        return None
    trace.queue = queue
    trace.tool = tool_name.replace("_", "-")
    trace.decision = ApprovalAuditEvidence()
    return trace.decision


def take_host_approval(queue, tool_name: str) -> ApprovalAuditEvidence | None:
    trace = _host_approval.get()
    if trace is None or not trace.active or trace.queue is not queue or trace.tool != tool_name:
        return None
    decision, trace.decision = trace.decision, None
    return decision


def security_call_names(feature_name: str | None, tool_name: str | None) -> tuple[str, str]:
    """The feature and tool of a call, as the security hook names them.

    The security hook keys its permission read, its approval request and a
    dispatch approval on these names, so anything that matches a call
    against that approval must name the call the same way (#4821).
    """
    return feature_name or "unknown", tool_name or "unknown"


def same_arguments(left: Any, right: Any) -> bool:
    """Equal at every level, and of the same type at every level.

    ``==`` treats ``1``, ``1.0`` and ``True`` as one value, in a dict key as
    well as in a value, so two calls a tool can tell apart compare equal.
    Here they differ.
    """
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        typed = {(type(key), key): value for key, value in right.items()}
        return len(left) == len(right) and all(
            (type(key), key) in typed and same_arguments(value, typed[(type(key), key)])
            for key, value in left.items()
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(map(same_arguments, left, right))
    return left == right


@dataclass
class DispatchApproval:
    """A person's ``once`` approval of one dispatch at its PRE_SUBAGENT_CALL (#4821).

    Bound to the approval queue that asked, to the dispatch's own task, and
    to the exact call. The dispatch's PRE_TOOL_USE pass hands it to that
    queue, which runs every check it runs for any request and skips only the
    second human wait. The call then runs only with the arguments the person
    approved (:func:`dispatch_approval_refusal`).
    """

    queue: Any
    feature_name: str
    tool_name: str
    tool_input: Any
    #: The task the approval was given in: the dispatch's own. A task it
    #: started, or any other, can neither take it nor spend it.
    task: Any = field(default=None, repr=False)

    def answers(self, queue: Any, feature_name: str, tool_name: str, tool_input: Any) -> bool:
        """Whether this approval is for this call, asked on this queue."""
        return (
            self.queue is queue
            and self.feature_name == feature_name
            and self.tool_name == tool_name
            and same_arguments(self.tool_input, tool_input or {})
        )


@dataclass
class _DispatchApproval:
    active: bool = True
    #: The approval a person gave at this dispatch's PRE_SUBAGENT_CALL,
    #: until its PRE_TOOL_USE pass takes it.
    granted: DispatchApproval | None = None
    #: The approval that pass took, until the dispatch checks the arguments
    #: it is about to execute against it.
    taken: DispatchApproval | None = None


_dispatch_approval: ContextVar[_DispatchApproval | None] = ContextVar(
    "feature_dispatch_approval", default=None)


@asynccontextmanager
async def feature_dispatch_scope():
    """Make one feature dispatch's two security passes one question (#4821).

    A feature-as-subagent dispatch fires PRE_SUBAGENT_CALL and then, around
    ``execute_as_subagent``, PRE_TOOL_USE with the same arguments, so that
    PRE_TOOL_USE-only hooks see dispatches too (PR #1385). The security hook
    is registered on both and reads the same permission key both times. For
    ALLOW, AUTO and DENY the second read repeats the first; for an ASK it was
    a second approval request, and a person who approved the dispatch once
    was asked again about the identical call.

    The scope carries a person's approval from the first pass to the second
    pass of this dispatch only. Every other dispatch, every call the
    dispatched subagent makes, and every task started inside the scope asks
    on its own. The second pass still goes through the approval queue, so
    every check other than the person's answer runs on it, as on any
    request: a sponsor policy, for one, is applied only to that pass.
    """
    trace = _DispatchApproval()
    token = _dispatch_approval.set(trace)
    try:
        yield
    finally:
        trace.active = False
        _dispatch_approval.reset(token)


def grant_dispatch_approval(queue: Any, feature_name: str, tool_name: str, tool_input: Any) -> bool:
    """Record a person's ``once`` approval of this dispatch's PRE_SUBAGENT_CALL ask on ``queue``."""
    trace = _dispatch_approval.get()
    if trace is None or not trace.active:
        return False
    trace.granted = DispatchApproval(
        queue, feature_name, tool_name, deepcopy(tool_input or {}),
        task=asyncio.current_task(),
    )
    return True


def take_dispatch_approval(
    queue: Any, feature_name: str, tool_name: str, tool_input: Any,
) -> DispatchApproval | None:
    """The approval a person already gave this PRE_TOOL_USE pass's call, if any.

    Only the dispatch's own task can take it. A task started inside the
    scope inherits the scope's context, and with it the grant, but not the
    task: its call asks on its own and leaves the grant alone. In the
    dispatch's task the grant is single use, and taken by the first
    PRE_TOOL_USE pass after it, match or not: the dispatch's own pass comes
    before its subagent runs, so no later call can find the grant. Arguments
    rewritten between the two passes, even only in type, do not match, nor
    does a pass asking another queue, and the call is asked about again.
    """
    trace = _dispatch_approval.get()
    if trace is None or not trace.active or trace.granted is None:
        return None
    if trace.granted.task is not asyncio.current_task():
        return None
    granted, trace.granted = trace.granted, None
    if not granted.answers(queue, feature_name, tool_name, tool_input):
        return None
    trace.taken = granted
    return granted


def dispatch_approval_refusal(
    hook_input: Any, hook_output: Any, *, feature_name: str | None, tool_name: str | None,
) -> BlockedDecision | None:
    """Refuse a dispatch whose arguments changed after its pass took the person's approval.

    Call once the dispatch's PRE_TOOL_USE chain has allowed it, before it
    runs. When that pass took the approval, the arguments the chain decided
    on, which are the ones that execute (:func:`decided_tool_input`), must be
    the arguments the person approved: a hook after the security hook may
    have rewritten them. ``None`` when they match, or when the pass took no
    approval.

    Only the dispatch's own call is checked. A call of another feature or
    tool that reaches this check first in the dispatch's task, such as one a
    later hook in the dispatch's chain runs, is not the call the person
    approved: it gets ``None`` and leaves the approval for the dispatch's own
    check. ``feature_name`` and ``tool_name`` name the call that will run,
    and come from the caller, never from ``hook_input``: a hook is handed the
    caller's ``HookInput`` and may rename it, which must not move the call
    out of this check.
    """
    trace = _dispatch_approval.get()
    if trace is None or trace.taken is None or trace.taken.task is not asyncio.current_task():
        return None
    if (trace.taken.feature_name, trace.taken.tool_name) != security_call_names(feature_name, tool_name):
        return None
    taken, trace.taken = trace.taken, None
    if same_arguments(taken.tool_input, decided_tool_input(hook_input, hook_output) or {}):
        return None
    return BlockedDecision(
        PermissionDecision.DENY,
        f"{taken.feature_name}.{taken.tool_name} was not run: its arguments changed after "
        "a person approved it at its dispatch gate",
    )


@dataclass(frozen=True)
class BlockedDecision:
    """A hook decision that blocks execution (DENY or ASK).

    Carries the normalized reason plus the canonical tool-shaped error
    string / envelope every dispatch surface returns, so the wording
    ("Permission denied: …" / "Approval required: …") stays identical
    across the chat, subagent, and scheduler paths.
    """

    decision: PermissionDecision
    reason: str
    #: The enforcing hook whose failure (a raise or a timeout) produced this
    #: DENY, or ``None`` when a hook decided it. A failed hook decided
    #: nothing: the manager failed closed on its behalf (#3749).
    failed_hook: Optional[str] = None
    #: The hook whose DENY or ASK this is, as the hook manager recorded it,
    #: or ``None`` when that is not known (a failed hook, an output no
    #: manager chain produced). An identifier, never the hook's reason
    #: (#3873).
    deciding_hook: Optional[str] = None

    @property
    def is_ask(self) -> bool:
        return self.decision == PermissionDecision.ASK

    @property
    def error_class(self) -> str:
        """The ``error_class`` a refused call's dispatch row names (#3953)."""
        return "ApprovalRequired" if self.is_ask else "PermissionDenied"

    @property
    def error(self) -> str:
        prefix = (
            "Approval required"
            if self.decision == PermissionDecision.ASK
            else "Permission denied"
        )
        return f"{prefix}: {self.reason}"

    @property
    def envelope(self) -> dict:
        """The ``{"success": False, "error": ...}`` blocking envelope."""
        return {"success": False, "error": self.error}


def evaluate_blocking_decision(
    hook_output: Any,
    *,
    deny_reason_default: str = "Blocked by security policy",
    ask_reason_default: str = "Requires approval",
) -> Optional[BlockedDecision]:
    """Return a :class:`BlockedDecision` when the hook output blocks
    execution, or ``None`` when the tool/prompt may proceed.

    Blocking states (all fail-CLOSED):

    - ``permission_decision == DENY`` → blocked, "Permission denied".
    - ``permission_decision == ASK`` → blocked, "Approval required"
      (the call is queued for approval; it must NOT run now).
    - ``continue_execution is False`` with no explicit DENY/ASK → treated
      as a DENY-equivalent stop.

    A DENY the hook manager produced because an enforcing hook failed is
    still blocking, and carries the hook's name in ``failed_hook``. A decided
    DENY or ASK carries the deciding hook's name in ``deciding_hook``.
    """
    if hook_output is None:
        return None

    decision = getattr(hook_output, "permission_decision", None)
    reason_attr = getattr(hook_output, "permission_reason", None)
    decided_by = deciding_hook(hook_output)

    if decision == PermissionDecision.DENY:
        return BlockedDecision(
            PermissionDecision.DENY,
            reason_attr or deny_reason_default,
            failed_hook=(
                hook_output.failed_hook
                if isinstance(hook_output, FailedHookDenial)
                else None
            ),
            deciding_hook=decided_by,
        )
    if decision == PermissionDecision.ASK:
        return BlockedDecision(
            PermissionDecision.ASK,
            reason_attr or ask_reason_default,
            deciding_hook=decided_by,
        )

    if getattr(hook_output, "continue_execution", True) is False:
        reason = (
            reason_attr
            or getattr(hook_output, "stop_reason", None)
            or deny_reason_default
        )
        return BlockedDecision(
            PermissionDecision.DENY, reason, deciding_hook=decided_by
        )

    return None


def decided_tool_input(hook_input: Any, hook_output: Any) -> Any:
    """The arguments a PRE-hook chain decided on, whatever it decided.

    The manager threads a MODIFY rewrite into ``hook_input.tool_input`` for
    the next hook, and a hook may also mutate that payload in place, so it
    holds the arguments as they stood when the deciding hook ran. A deciding
    output's own ``updated_input`` overrides it (#3953). An executed call runs
    with these and a refused one is recorded with them: a redaction a hook made
    before a later hook denied is never undone in the record.

    Detach the decided binding from retained hook inputs and outputs before
    task or claim persistence awaits. The same owned values then supply the
    request record, effect digest, execution and audit.
    """
    updated = getattr(hook_output, "updated_input", None)
    return deepcopy(updated if updated is not None else hook_input.tool_input)
