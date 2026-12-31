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
import logging
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

from kestrel_sdk.hooks.base import PermissionDecision

from kestrel_sovereign.hooks.manager import (
    FailedHookDenial,
    deciding_hook,
    governed_call_id,
)

if TYPE_CHECKING:
    from kestrel_sovereign.constitution.grants import GrantResolution

logger = logging.getLogger(__name__)

__all__ = [
    "ApprovalAuditEvidence", "BlockedDecision", "CallCheck", "DispatchApproval",
    "arguments_refusal", "begin_host_approval", "call_check_scope", "decided_tool_input",
    "dispatch_approval_refusal", "evaluate_blocking_decision", "feature_dispatch_scope",
    "grant_dispatch_approval", "host_approval_scope", "is_json_object", "pinned_call_identity",
    "same_arguments", "take_dispatch_approval", "take_host_approval",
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


def pinned_call_identity(call: Any) -> tuple[str, str] | None:
    """The feature and tool a call is, as the hooks manager pins them; ``None``
    when either is missing, empty or not a plain ``str``, whose subclass can
    claim to equal any name (#4821).

    ``feature_name`` and ``tool_name`` are fixed fields: the manager records
    them from the caller's input before the first hook, builds every hook's
    view from that record, denies a hook that changes its view's, and never
    writes them to the caller's input (#4849). So a hook's view and the
    caller's input after the chain carry the same identity, and nothing else
    names the call. A dispatch approval is given, taken and checked against
    this identity only. A call without one is not matched to any approval:
    its person is asked.
    """
    feature_name, tool_name = call.feature_name, call.tool_name
    if not (type(feature_name) is str and feature_name and type(tool_name) is str and tool_name):
        return None
    return feature_name, tool_name


#: The leaf types a tool call's arguments have as JSON carries them (#4821).
#: A value's type is matched against them by identity only: a class can claim
#: to equal any of them, and share its hash, through its metaclass, so
#: membership by ``in``, which compares with ``==``, would admit it.
_JSON_LEAVES = (str, int, float, bool, type(None))


def is_json_object(value: Any) -> bool:
    """Whether ``value`` is a JSON object: exactly a ``dict``, never a
    subclass, whose keys are all exactly ``str`` (#4821).

    A call takes keyword arguments, so the arguments a dispatch site runs and
    records, and a person approves, are one, or the call does not run.
    """
    return type(value) is dict and all(type(key) is str for key in value)


def same_arguments(left: Any, right: Any) -> bool:
    """Equal at every level, as JSON values of exactly the same types.

    Only JSON's own types compare: a ``dict`` with ``str`` keys, a ``list``,
    and ``str``, ``int``, ``float``, ``bool`` and ``None`` leaves, each of
    exactly that type, never a subclass, and compared by that built-in
    type's own equality, so no code the compared values supply runs. Every
    type is matched by identity (``is``), never by ``==`` or a hash, which
    a class can define for itself through its metaclass. ``1``, ``1.0`` and
    ``True`` differ. Anything else, such as a tuple, a set or an object of
    another type, counts as changed even when compared with itself, so the
    person is asked again.
    """
    if type(left) is not type(right):
        return False
    kind = type(left)
    if kind is dict:
        return (
            len(left) == len(right)
            and is_json_object(left)
            and is_json_object(right)
            and all(key in right and same_arguments(value, right[key])
                    for key, value in left.items())
        )
    if kind is list:
        return len(left) == len(right) and all(map(same_arguments, left, right))
    return any(kind is leaf for leaf in _JSON_LEAVES) and left == right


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


@dataclass
class CallCheck:
    """One call site's PRE_TOOL_USE pass, from before its chain to its check (#4821).

    Opened for one ``HookInput``, the site's own, and only the chain the
    hooks manager runs for that input sees it (:func:`governed_call_id`). A
    dispatch approval that chain's security pass takes is held here, so the
    site's own check of the call it will run finds it
    (:func:`dispatch_approval_refusal`), and no other check does. A call
    another hook makes in the same task, through a site of its own or through
    a site that opens no check, runs a chain for another input: it can
    neither take the approval for this check nor use it up. The check keeps
    the approval it holds and nothing else; it names the call by the
    approval's pinned identity only.
    """

    #: ``id`` of the ``HookInput`` the site opened this check for. Only the
    #: ``id`` is kept: no hook may reach the caller's input (#4847).
    call_id: int
    #: The approval this pass's chain took, if it took one, until the site's
    #: check of the call reads it.
    taken: DispatchApproval | None = None
    #: Whether the site's scope is still open. It closes on every way out of
    #: the scope, an exception and a cancellation included; a closed check
    #: takes nothing, and refuses an approval it still holds.
    open: bool = True


_call_check: ContextVar[CallCheck | None] = ContextVar("dispatch_call_check", default=None)


@contextmanager
def call_check_scope(call: Any):
    """Open a call site's :class:`CallCheck` for ``call``, its own ``HookInput``.

    The site runs its PRE_TOOL_USE chain for ``call`` inside the scope, and
    passes the check to :func:`dispatch_approval_refusal` inside the scope
    too, once the chain has allowed the call, before the call runs. The check
    ends with the scope.
    """
    check = CallCheck(call_id=id(call))
    token = _call_check.set(check)
    try:
        yield check
    finally:
        check.open = False
        _call_check.reset(token)


def grant_dispatch_approval(queue: Any, call: Any, tool_input: Any) -> bool:
    """Record a person's ``once`` approval of this dispatch's PRE_SUBAGENT_CALL ask on ``queue``.

    ``call`` is the hook's view of the call, whose identity the hooks manager
    pinned (:func:`pinned_call_identity`). A call without one grants nothing.
    The approval holds a copy of exactly the arguments the person was asked
    about, and only a JSON object (:func:`is_json_object`) can be approved:
    a call asked about with anything else, none included, grants nothing,
    and its person is asked again (#4821).
    """
    trace = _dispatch_approval.get()
    identity = pinned_call_identity(call)
    if trace is None or not trace.active or identity is None or not is_json_object(tool_input):
        return False
    trace.granted = DispatchApproval(
        queue, *identity, deepcopy(tool_input), task=asyncio.current_task(),
    )
    return True


def take_dispatch_approval(queue: Any, call: Any) -> DispatchApproval | None:
    """The approval a person already gave this PRE_TOOL_USE pass's call, if any.

    ``call`` is the hook's view of the call. Only the dispatch's own task can
    take it. A task started inside the scope inherits the scope's context,
    and with it the grant, but not the task: its call asks on its own and
    leaves the grant alone. In the dispatch's task the grant is single use,
    and taken by the first PRE_TOOL_USE pass after it, match or not: the
    dispatch's own pass comes before its subagent runs, so no later call can
    find the grant.

    It answers only the call it was given for: the same pinned identity, the
    same arguments (rewritten between the two passes, even only in type, they
    do not match) and the same queue. A pass whose call has no pinned
    identity does not take it either, nor does a pass whose chain is not the
    one an open :func:`call_check_scope` was opened for, which would leave no
    check of the arguments that execute. The person is then asked again.
    """
    trace = _dispatch_approval.get()
    if trace is None or not trace.active or trace.granted is None:
        return None
    if trace.granted.task is not asyncio.current_task():
        return None
    granted, trace.granted = trace.granted, None
    identity, check = pinned_call_identity(call), _call_check.get()
    if (identity is None or check is None or not check.open
            or check.call_id != governed_call_id()
            or not granted.answers(queue, *identity, call.tool_input)):
        return None
    check.taken = granted
    return granted


def arguments_refusal(decided: Any) -> BlockedDecision | None:
    """Refuse a call whose hooks decided on arguments that are not a JSON object.

    ``decided`` is a dispatch site's one snapshot of the arguments its hooks
    decided on (:func:`decided_tool_input`). The site runs the call with that
    snapshot and records it, and with nothing else (#4821). A call takes
    keyword arguments, so a snapshot that is not a JSON object
    (:func:`is_json_object`) cannot run, and no earlier view of the call runs
    in its place: the call is refused (DENY) and the refusal is logged.
    ``None`` when ``decided`` is a JSON object.
    """
    if is_json_object(decided):
        return None
    reason = "The call was not run: the arguments its hooks decided on are not a JSON object"
    logger.warning("Call refused at its call site: %s", reason)
    return BlockedDecision(PermissionDecision.DENY, reason)


def dispatch_approval_refusal(check: CallCheck, hook_input: Any, decided: Any) -> BlockedDecision | None:
    """Refuse a dispatch that is not the call a person approved at its dispatch gate.

    Call inside the site's :func:`call_check_scope`, once its PRE_TOOL_USE
    chain for ``hook_input`` has allowed the call, before it runs.
    ``decided`` is the site's one snapshot of the arguments that chain
    decided on (:func:`decided_tool_input`): the site runs the call with that
    snapshot and records it, and with nothing else, so the arguments checked
    here are the arguments that run. It uses the check up: the approval it
    held is gone afterwards, whatever the answer. ``None`` when the chain
    took no approval: the call was decided without one. When it took one,
    the call must be the call the person approved, or it is refused and the
    refusal is logged:

    - checked by the site that took it, while its scope is open, for the
      input the scope was opened for;
    - the same identity, read from ``hook_input``, the site's own input,
      whose fixed fields the hooks manager pinned and no hook was handed
      (:func:`pinned_call_identity`). A missing or different identity cannot
      happen while the manager pins it, and is refused if it does: the
      approval was given for another call, nobody approved this one, and
      nobody can be asked here;
    - the same arguments: ``decided``, exactly, as JSON values
      (:func:`same_arguments`). A hook after the security hook may have
      rewritten them. Arguments that are not an object, even none at all,
      are not the arguments a person approved.
    """
    taken, check.taken = check.taken, None
    if taken is None:
        return None
    approved = f"{taken.feature_name}.{taken.tool_name}"
    if not check.open or check.call_id != id(hook_input):
        reason = (f"{approved} was approved at its dispatch gate, but was checked outside "
                  "the call site that took the approval, and was not run")
    elif pinned_call_identity(hook_input) != (taken.feature_name, taken.tool_name):
        reason = (f"{approved} was approved at its dispatch gate, but the call here is not "
                  "that call, and was not run")
    elif same_arguments(taken.tool_input, decided):
        return None
    else:
        reason = (f"{approved} was not run: its arguments changed after a person approved "
                  "it at its dispatch gate")
    logger.warning("Dispatch approval refused at its call site: %s", reason)
    return BlockedDecision(PermissionDecision.DENY, reason)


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
