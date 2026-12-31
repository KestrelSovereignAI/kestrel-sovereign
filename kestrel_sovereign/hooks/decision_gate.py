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

from contextlib import asynccontextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from kestrel_sdk.hooks.base import PermissionDecision

from kestrel_sovereign.hooks.manager import FailedHookDenial, deciding_hook

if TYPE_CHECKING:
    from kestrel_sovereign.constitution.grants import GrantResolution

__all__ = [
    "ApprovalAuditEvidence", "BlockedDecision", "DispatchApproval", "begin_host_approval",
    "decided_tool_input", "evaluate_blocking_decision", "feature_dispatch_scope",
    "grant_dispatch_approval", "host_approval_scope", "take_dispatch_approval",
    "take_host_approval",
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


@dataclass(frozen=True)
class DispatchApproval:
    """A person's ``once`` approval of one dispatch at its PRE_SUBAGENT_CALL (#4821).

    Bound to the approval queue that asked and to the exact call. The
    dispatch's PRE_TOOL_USE pass hands it to that queue, which runs every
    check it runs for any request and skips only the second human wait.
    """

    queue: Any
    feature_name: str
    tool_name: str
    tool_input: Any

    def answers(self, queue: Any, feature_name: str, tool_name: str, tool_input: Any) -> bool:
        """Whether this approval is for this call, asked on this queue."""
        return self.queue is queue and (
            self.feature_name, self.tool_name, self.tool_input,
        ) == (feature_name, tool_name, tool_input or {})


@dataclass
class _DispatchApproval:
    active: bool = True
    #: The approval a person gave at this dispatch's PRE_SUBAGENT_CALL,
    #: until its PRE_TOOL_USE pass takes it.
    granted: DispatchApproval | None = None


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
    pass of this dispatch only. Every other dispatch, and every call the
    dispatched subagent makes, asks on its own. The second pass still goes
    through the approval queue, so every check other than the person's
    answer runs on it, as on any request: a sponsor policy, for one, is
    applied only to that pass.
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
    trace.granted = DispatchApproval(queue, feature_name, tool_name, deepcopy(tool_input or {}))
    return True


def take_dispatch_approval(
    queue: Any, feature_name: str, tool_name: str, tool_input: Any,
) -> DispatchApproval | None:
    """The approval a person already gave this PRE_TOOL_USE pass's call, if any.

    Single use, and taken by the first PRE_TOOL_USE pass after the grant,
    match or not: the dispatch's own pass comes before its subagent runs,
    so no later call can find the grant. Arguments rewritten between the two
    passes do not match, nor does a pass asking another queue, and the call
    is asked about again.
    """
    trace = _dispatch_approval.get()
    if trace is None or not trace.active or trace.granted is None:
        return None
    granted, trace.granted = trace.granted, None
    return granted if granted.answers(queue, feature_name, tool_name, tool_input) else None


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
