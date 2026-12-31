"""
Kestrel Security - Queue-based Approval System.

This module provides a queue for pending approval requests, allowing
the agent to stack requests while waiting for user decisions.
"""

import asyncio
import logging
import math
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Awaitable, Callable, Dict, List, Optional
from uuid import uuid4
from copy import deepcopy
from kestrel_sdk.tools import NativeActionContext
from kestrel_sovereign.turn_scope import turn_scoped
from kestrel_sovereign.hooks.decision_gate import ApprovalAuditEvidence, DispatchApproval
from kestrel_sovereign.tools.native_action import snapshot_action_context

from kestrel_sovereign.execution_custody import (
    execution_terminal_error,
    is_execution_control_error,
)

from .args_summary import summarize_args

if TYPE_CHECKING:
    from kestrel_sovereign._async_ownership import OwnedOperation
    from kestrel_sovereign.security.auto_approve import AutoApprovePolicy

    from .permissions import PermissionStore, ToolGrant

logger = logging.getLogger(__name__)

#: The inner gates a tool's own grant may resolve, each opted in by ruling
#: (#4737: rv-4737-1 section 3, rv-4737-2 objection 1). An entry is the inner
#: key, the owner's ``agent.features`` key, the owner's class as
#: ``module.qualname``, and the tool. The class is named by module and
#: qualified name, so an unrelated class that shares the bare name never
#: matches. ``request_approval(..., on_behalf_of=...)`` grants nothing for a
#: declaration outside this set.
DECLARED_TOOL_GATES = frozenset({
    ("talon", "setup_workspace", "TalonCoordinatorFeature",
     "kestrel_feature_talon.feature.TalonCoordinatorFeature", "talon_setup_workspace"),
})


@dataclass(frozen=True)
class _DeclaredGate:
    """What both keys of a declared inner gate say (#4737).

    ``grant`` is set only when nothing on either key denies or asks.
    """
    denies: bool
    asks: bool
    grant: Optional["ToolGrant"]


class ApprovalStatus(Enum):
    """Status of an approval request."""
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    TIMEOUT = "timeout"
    # The original tool-call awaiter was cancelled (Cloud Run request
    # timeout, SSE disconnect, client abort) before a decision landed.
    # Distinct from PENDING (still awaitable), APPROVED/DENIED (decision
    # landed while the awaiter was alive), and TIMEOUT (removed by the
    # awaiter itself). A late decision on an AWAITER_GONE request still
    # persists the scope rule for future calls, but the in-flight call is
    # orphaned — see submit_decision / request_approval. (#2558)
    AWAITER_GONE = "awaiter_gone"
    # The turn that raised the request was stopped while it was pending
    # (#4821). Like TIMEOUT, the awaiter itself removes it and withdraws the
    # modal: there is no call left for an answer to release.
    STOPPED = "stopped"


@dataclass
class ApprovalRequest:
    """
    A pending approval request in the queue.

    When a tool requires user approval, a request is created and the
    execution waits on resume_event until the user makes a decision.
    """
    id: str
    feature_name: str
    tool_name: str
    tool_args: Dict
    created_at: datetime
    # Optional wall-clock cap. ``None`` means "wait indefinitely for
    # the user" — appropriate for interactive approvals where the
    # user owns the timing. A finite value is for batch/automation
    # callers that want a deterministic abandon point. Stale-request
    # cleanup is the operator's responsibility via
    # ``ApprovalQueue.sweep_stale``, not an implicit per-request
    # timer the user never sees. Earlier defaults (300s, then 3600s)
    # were both arbitrary and both produced the same disappear-modal
    # shape, just with different mean-time-to-bug.
    timeout_seconds: Optional[float] = None
    status: ApprovalStatus = ApprovalStatus.PENDING

    # For resumption after approval
    resume_event: asyncio.Event = field(default_factory=asyncio.Event)
    # Approval scope ("once"/"session"/"always") on approve, or the
    # denial provenance on deny: "user_denied" (a human pressed deny via
    # the deny tool) vs "cancelled"/"cancelled_all" (task torn down, not a
    # user decision). Distinct from the operator/auto policy "denied" that
    # ``request_approval`` early-returns without ever creating a request.
    user_decision: Optional[str] = None
    # Which kind of call this was: a tool execution, or a feature-as-subagent
    # DISPATCH (#3107). Carried on the request because the decision may be
    # persisted minutes later, on a different task, long after the hook that
    # knew which event fired has returned. Both writers must agree — a search
    # that excludes dispatch envelopes is only correct if EVERY door labels
    # them.
    audit_action: str = "tool_execution"
    # Terminal decision failure belongs to the original waiter. Never serialized.
    awaiter_error: BaseException | None = field(default=None, repr=False)
    decision_operation: Optional["OwnedOperation"] = field(default=None, repr=False)
    native_action: NativeActionContext | None = None
    invocation_id: str | None = None
    once_only: bool = False
    sovereign_once: bool = False
    decision_deadline: float | None = None
    channel_retirement: str | None = None
    audit_evidence: ApprovalAuditEvidence | None = field(default=None, repr=False)
    # The raising turn's Stop flag (#4821). Never serialized. A listener that
    # holds the wait while it prompts (a private channel) reads it through
    # ``turn_stopped`` and returns, so Stop ends the wait it holds too.
    stop_requested: Optional[Callable[[], bool]] = field(default=None, repr=False, compare=False)

    def turn_stopped(self) -> bool:
        """Whether the turn that raised this request was stopped."""
        return self.stop_requested is not None and self.stop_requested()

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        value = {
            "id": self.id,
            "feature_name": self.feature_name,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "created_at": self.created_at.isoformat(),
            "timeout_seconds": self.timeout_seconds,
            "status": self.status.value,
            "user_decision": self.user_decision,
        }
        if self.native_action is not None:
            value['native_action'] = self.native_action.to_dict()
        return value


@dataclass(frozen=True)
class DecisionResult:
    """Result of applying a user's approval-queue decision."""

    in_memory: bool
    persisted: bool
    error: Optional[str] = None
    # Set when the decider may not make this decision: one of the
    # ``policy_authority`` codes, which the approval route answers with.
    code: Optional[str] = None
    # True when the decision was accepted for a request whose original
    # tool-call awaiter had already been cancelled (AWAITER_GONE). The
    # scope rule is still persisted (future calls benefit), but the
    # in-flight call is orphaned — the frontend should prompt a retry.
    # (#2558)
    awaiter_gone: bool = False

    def __bool__(self) -> bool:
        """Back-compat truthiness for callers that only need acceptance."""
        return self.in_memory


@dataclass(frozen=True)
class DenialClassification:
    """Provenance of an ``approved=False`` result from ``request_approval``.

    ``request_approval`` returns ``(False, scope)`` for several distinct
    reasons, and only one of them — an explicit human "deny" — is a real
    user denial. Every consumer that reports the outcome (SecurityHook,
    ComputeFeature, KeysFeature, the CLI, the Talon verifier, …) must branch
    on the provenance so a policy block, a headless ``no_approver``
    short-circuit (#2029), a timeout, or a torn-down task is never mislabeled
    as "the user said no" (#1542). This is the single source of truth for that
    classification so the consumers can't drift apart.
    """

    scope: str
    is_user_denial: bool
    reason: str        # machine category, suitable for audit/metadata
    description: str   # human-readable phrase for messages
    #: Nobody answered: the request timed out, or an earlier one in the same
    #: turn did and this one was never raised. Asking again in the turn
    #: reaches nobody, so a consumer's message says not to (#4821).
    unanswered: bool = False

    @property
    def undecided(self) -> bool:
        """The request ended before anybody decided it (``_UNDECIDED_SCOPES``).
        A consumer that records a lasting verdict, such as a rejected script,
        must not record one for it (#4821)."""
        return self.scope in _UNDECIDED_SCOPES

    def refusal(self, subject: str) -> str:
        """The model-facing sentence for a call this denial refused.

        An unanswered request says plainly that the call did not run and must
        not be asked for again in the turn. ``approval request timed out``
        alone read as a transient error, and the model retried it into a
        fresh wait each time (#4821).
        """
        text = f"{subject} not approved — {self.description}."
        if self.unanswered:
            text += (
                " It was not run. Do not request it again in this turn; tell "
                "whoever asked that it needs operator approval."
            )
        return text


# Non-user-denial provenance scopes → (audit reason, human description). Any
# scope NOT in this map (notably "user_denied", or a user-chosen approve scope
# returned with approved=False) is treated as a genuine user denial.
_NON_USER_DENIAL_SCOPES: Dict[str, tuple] = {
    "denied": ("policy_denied", "blocked by an operator/auto policy"),
    "policy_unavailable": ("policy_unavailable", "the permission policy could not be checked"),
    "no_approver": (
        "no_approver",
        "no interactive approver is available (headless/test instance)",
    ),
    "timeout": ("timeout", "the approval request timed out"),
    "unanswered": (
        "unanswered",
        "an earlier approval request in this turn, for the same approver, "
        "timed out with no answer, so this request was not queued",
    ),
    "stopped": (
        "stopped",
        "the turn was stopped, so the approval request was withdrawn",
    ),
    "unverified_turn": (
        "unverified_turn",
        "this turn's message was relayed or its sender is not verified, so it "
        "cannot ask the Sovereign; make the change directly in the console, "
        "signed in with the host key",
    ),
    "cancelled": ("cancelled", "the approval request was cancelled"),
    "cancelled_all": ("cancelled", "the approval request was cancelled"),
}


# Scopes that mean nobody answered the request (#4821).
_UNANSWERED_SCOPES = frozenset({"timeout", "unanswered"})
# Scopes with which a request ended before anybody decided it: nobody
# answered, its turn was stopped, or it was cancelled (a channel prompt that
# failed or expired, a torn-down task) (#4821).
_UNDECIDED_SCOPES = _UNANSWERED_SCOPES | frozenset({"stopped", "cancelled", "cancelled_all"})


def classify_denial(scope: Optional[str]) -> DenialClassification:
    """Classify the ``scope`` of an ``approved=False`` approval result.

    Returns a :class:`DenialClassification` whose ``is_user_denial`` is True
    only for an explicit human deny. Consumers should report
    ``denied_by_user`` / "denied by user" strictly off ``is_user_denial`` and
    use ``reason`` / ``description`` for everything else.
    """
    key = scope or ""
    if key in _NON_USER_DENIAL_SCOPES:
        reason, description = _NON_USER_DENIAL_SCOPES[key]
        return DenialClassification(
            scope=key,
            is_user_denial=False,
            reason=reason,
            description=description,
            unanswered=key in _UNANSWERED_SCOPES,
        )
    return DenialClassification(
        scope=key or "user_denied",
        is_user_denial=True,
        reason="user_denied",
        description="denied by the user",
    )


# Type for the SSE callbacks
OnRequestAddedCallback = Callable[[ApprovalRequest], Awaitable[None]]
# ``reason`` is one of "timeout" | "cancelled" — the request exited
# ``request_approval`` without a user submit, so any UI showing the modal
# must withdraw it. See #877.
OnRequestWithdrawnCallback = Callable[[ApprovalRequest, str], Awaitable[None]]


@dataclass(frozen=True)
class ChannelListener:
    """A bounded offer owns notification of both the app and the private channel."""

    notify: OnRequestAddedCallback
    lifetime_seconds: float
    offers: Callable[[ApprovalRequest], bool] | None = None

    def __post_init__(self):
        if not math.isfinite(self.lifetime_seconds) or self.lifetime_seconds <= 0:
            raise ValueError("Require a finite positive channel lifetime")


OWNER_DECISION_REQUIRED = "Owner decision required"


class _PrivateChannelTap:
    """The owner's tap on a private-channel prompt, as the decider.

    Only :meth:`ApprovalQueue.submit_channel_decision` supplies it, after
    checking the request is an ordinary live tool call; it approves once or
    denies, never anything lasting and never a Sovereign-only request.
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "PRIVATE_CHANNEL_TAP"


PRIVATE_CHANNEL_TAP = _PrivateChannelTap()


def _decider_refusal(decider, approved: bool, scope: str) -> Optional[tuple[str, str]]:
    """Why ``decider`` may not make this decision, as ``(code, message)``, or
    ``None`` if it may.

    A decision on a pending request is a person's (rv-security-routes-3).
    Every decision names who made it, and nothing here reads the turn's
    caller: a model tool call inherits that, so reading it would let the
    agent approve itself or another turn.
    """
    from kestrel_sovereign.agent.turn_lifecycle import current_turn_is_signal_driven
    from kestrel_sovereign.auth import CallerContext
    from kestrel_sovereign.features.security.policy_authority import (
        OWNER_DECISION_REQUIRED_CODE,
        SECURITY_OPERATOR_MESSAGE,
        SECURITY_OPERATOR_REQUIRED,
        SOVEREIGN_AUTHORITY_MESSAGE,
        SOVEREIGN_AUTHORITY_REQUIRED,
        holds_policy_authority,
        is_lasting_decision,
        is_security_operator,
    )

    lasting = is_lasting_decision(approved, scope)
    if decider is None:
        return OWNER_DECISION_REQUIRED_CODE, OWNER_DECISION_REQUIRED
    if decider is PRIVATE_CHANNEL_TAP:
        return (SOVEREIGN_AUTHORITY_REQUIRED, "A private channel decides only once") if lasting else None
    if not isinstance(decider, CallerContext):
        raise TypeError(f"A decision needs a CallerContext decider, not {type(decider).__name__}")
    if current_turn_is_signal_driven():
        # A wake, a peer's task or a scheduled turn has no person in it.
        return OWNER_DECISION_REQUIRED_CODE, OWNER_DECISION_REQUIRED
    if not is_security_operator(decider):
        return SECURITY_OPERATOR_REQUIRED, SECURITY_OPERATOR_MESSAGE
    if lasting and not holds_policy_authority(decider):
        return SOVEREIGN_AUTHORITY_REQUIRED, SOVEREIGN_AUTHORITY_MESSAGE
    return None


class ApprovalQueue:
    """
    Queue-based approval system for tool calls.

    When a tool requires user approval, a request is added to the queue
    and the execution pauses until the user makes a decision. The UI
    receives SSE events to display pending requests.

    Example:
        queue = ApprovalQueue(on_request_added=emit_sse_event)

        # In security hook
        approved, scope = await queue.request_approval(
            feature_name="WalletAgent",
            tool_name="send_payment",
            tool_args={"amount": 100, "recipient": "alice"}
        )

        if approved:
            # User approved - scope is "once", "session", or "always"
            logger.info(f"Approved with scope: {scope}")
        else:
            # User denied or timeout
            logger.info("Denied")
    """

    def __init__(
        self,
        on_request_added: Optional[OnRequestAddedCallback] = None,
        on_request_withdrawn: Optional[OnRequestWithdrawnCallback] = None,
        permission_store: Optional["PermissionStore"] = None,
        auto_approve_policy: Optional["AutoApprovePolicy"] = None,
        agent: Optional[object] = None,
    ):
        """
        Initialize the approval queue.

        Args:
            on_request_added: Optional async callback when a request is added.
                             Used to emit SSE events to the UI.
            on_request_withdrawn: Optional async callback when a request is
                             evicted without a user submit (timeout or task
                             cancellation). Used to emit SSE events so the UI
                             can withdraw any open modal — without this, the
                             user's modal would 404 on submit. See #877.
            permission_store: Optional store for persisting the user's scope
                             choice ("session"/"always") and writing audit
                             rows.  When set, every submitted approval
                             decision is persisted/audited centrally so that
                             callers don't have to remember to do it (#785).
                             When None, persistence is treated as unnecessary.
        """
        self._pending: Dict[str, ApprovalRequest] = {}
        self._resolved: Dict[str, ApprovalRequest] = {}
        self._on_request_added = on_request_added
        self._on_request_withdrawn = on_request_withdrawn
        self._permission_store = permission_store
        self._auto_approve_policy = auto_approve_policy
        self._agent = agent

    @property
    def pending_count(self) -> int:
        """Get the number of pending requests."""
        return len(self._pending)

    @property
    def pending_requests(self) -> List[ApprovalRequest]:
        """Get all pending requests."""
        return list(self._pending.values())

    _channel_listener = ContextVar("channel_approval_listener", default=None)

    @classmethod
    @contextmanager
    def bind_channel(cls, value):
        token = cls._channel_listener.set(value)
        try:
            yield
        finally:
            cls._channel_listener.reset(token)

    @contextmanager
    def channel_approvals(self, listener: ChannelListener):
        """Only this queue and invocation may forward a live prompt to a private channel."""
        from kestrel_sovereign.signals.context import get_current_signal

        if not isinstance(listener, ChannelListener):
            raise TypeError("A bounded ChannelListener is required")
        live = True
        origin = get_current_signal()

        def active():
            return live and get_current_signal() is origin

        with self.bind_channel((self, listener, active)):
            try:
                yield
            finally:
                live = False

    def _live_channel(self):
        channel = self._channel_listener.get()
        if channel is not None and channel[0] is self and channel[2]():
            return channel[1]
        return None

    @classmethod
    def interactive_channel_session(cls, queue=None) -> str | None:
        """A nested signal or a copied, retired turn cannot borrow the owner's waiter."""
        from kestrel_sovereign.signals.context import get_current_signal
        from kestrel_sovereign.signals.sources.channels import SOURCE_NAME

        signal = get_current_signal()
        binding = cls._channel_listener.get()
        if (
            binding and (queue is None or binding[0] is queue) and binding[2]()
            and signal is not None and signal.source == SOURCE_NAME
        ):
            return signal.session_id
        return None

    @classmethod
    def has_interactive_channel(cls, queue, session_id: str) -> bool:
        return bool(queue is not None and session_id and cls.interactive_channel_session(queue) == session_id)

    async def _notify_request_added(self, request: ApprovalRequest) -> None:
        await self._notify_ui(request)
        listener = self._live_channel()
        if listener is not None and request.status is ApprovalStatus.PENDING:
            await listener.notify(request)

    async def _notify_ui(self, request: ApprovalRequest) -> None:
        if self._on_request_added is None:
            return
        try:
            await self._on_request_added(request)
        except Exception as error:
            if is_execution_control_error(error):
                raise
            logger.warning("Failed to notify UI of approval request: %s", error, exc_info=True)

    async def request_approval(
        self,
        feature_name: str,
        tool_name: str,
        tool_args: Dict,
        timeout: Optional[float] = None,
        *,
        allow_blocking: bool = True,
        audit_action: str = "tool_execution",
        native_action: NativeActionContext | None = None,
        audit_evidence: ApprovalAuditEvidence | None = None,
        sovereign_once: bool = False,
        on_behalf_of: tuple[object, str] | None = None,
        approved_at_dispatch: DispatchApproval | None = None,
    ) -> tuple[bool, str]:
        """
        Queue a request and wait for user decision.

        This method blocks until the user approves, denies, or the
        wall-clock ``timeout`` (if any) elapses.

        Args:
            feature_name: Name of the feature making the request
            tool_name: Name of the tool requesting approval
            tool_args: Arguments to the tool (shown to user)
            timeout: Wall-clock seconds to wait. ``None`` (default) =
                wait indefinitely; the user owns the timing.
                Operators can call ``sweep_stale`` to clean up
                requests that are clearly abandoned. Pass a finite
                value only for batch/automation callers that need a
                deterministic abandon point.
            allow_blocking: When ``False``, a request that would otherwise
                queue-and-wait for an interactive approver instead returns a
                non-blocking ``(False, "no_approver")`` immediately. This is for
                background/non-interactive callers (e.g. a scheduler tick, #2111)
                that have no human attached to the approval queue and must not
                wedge their loop waiting forever — the same guarantee the #2029
                headless-test guard gives, generalized to any non-interactive
                caller regardless of ``is_test_instance``. The AUTO fast-path and
                policy ALLOW/DENY still resolve normally before this applies.
            on_behalf_of: ``(owner feature instance, tool name)``: the gate
                asks the same question as that tool's own permission, and the
                Sovereign's grant on the tool resolves it (#4737). The key is
                derived here, from the owner's key in the live
                ``agent.features``; the declaration binds only when the owner
                is that very instance, the tool is in its own ``get_tools()``,
                and the gate is in ``DECLARED_TOOL_GATES``. A declared gate
                reads every session override and stored row, under every
                spelling, on both keys: DENY anywhere denies, ALWAYS_ASK (or a
                level it cannot read) anywhere asks and skips the scoped
                allowlist. Only a stored AUTO or ALLOW on the tool's key whose
                origin is an operator edit grants; the call is then allowed as
                ``(True, "tool_grant")`` after a ``tool_grant_allowed`` audit
                row naming that row. A declaration that does not bind grants
                nothing and asks. Combining it with ``sovereign_once`` or a
                ``native_action`` raises ``ValueError``.
            approved_at_dispatch: the ``once`` approval a person gave this
                very call at its feature dispatch's PRE_SUBAGENT_CALL gate
                (#4821). Every check below runs as for any request: the
                Sovereign check, the sponsor policy, an explicit DENY, the
                auto paths and the no-approver guard. Only raising a second
                request and waiting on a person is skipped; the call is then
                approved ``once``, after a ``user_approved`` audit row whose
                choice is ``approved_at_dispatch``, and the dispatch runs it
                only with the approved arguments. It answers only an
                ordinary ``tool_execution`` request for its own call on this
                queue; anything else raises ``ValueError``.

        Returns:
            Tuple of (approved: bool, scope: str)
            - approved: True if user approved, False if denied or timeout
            - scope: on approve, "once"/"session"/"always" (or "auto" /
              "auto_approve:<id>" for policy auto-approval). On deny, the
              scope carries provenance: "user_denied" for an explicit human
              denial, "denied" for an operator/auto policy DENY,
              "no_approver" when the agent is a headless test instance with
              no one to answer the queue (#2029), and
              "timeout"/"cancelled"/"cancelled_all" when no user ever
              decided. Consumers MUST NOT treat anything but "user_denied"
              (or a user-chosen approve scope returned with approved=False)
              as a user denial (#1542).
        """
        from kestrel_sovereign.services.sponsor_dispatch import current_dispatch
        from kestrel_sovereign.verified_senders.standing import turn_may_ask_the_sovereign

        if on_behalf_of is not None and (sovereign_once or native_action is not None):
            raise ValueError(
                "on_behalf_of cannot be combined with sovereign_once or native_action: "
                "a tool's grant never resolves a Sovereign decision or a native action"
            )
        if approved_at_dispatch is not None and (
            sovereign_once
            or on_behalf_of is not None
            or native_action is not None
            or audit_action != "tool_execution"
            or not approved_at_dispatch.answers(self, feature_name, tool_name, tool_args)
        ):
            raise ValueError(
                "approved_at_dispatch answers only the ordinary tool_execution "
                "request for the call it was given for, on the queue that asked"
            )

        # Only a turn its caller wrote may put a decision before the
        # Sovereign; anything else raises no request and writes no row
        # (rv-bridge-authority-2). Checked first, so nothing below runs.
        if sovereign_once and not turn_may_ask_the_sovereign():
            logger.info(
                "ApprovalQueue raised no Sovereign request for %s.%s: the turn "
                "was not written by its caller",
                feature_name,
                tool_name,
            )
            return False, "unverified_turn"

        sponsor = current_dispatch()
        if (
            sponsor is not None
            and audit_action == "tool_execution"
            and sponsor.policy.allowance([feature_name, tool_name]) is None
        ):
            if self._permission_store is not None:
                await self._permission_store.log_decision(
                    feature_name=feature_name, tool_name=tool_name, action=audit_action,
                    decision="auto_denied", args_summary="Sponsor policy has no approved tool allowance",
                )
            return False, "denied"
        if native_action is not None:
            native_action = snapshot_action_context(native_action)
        if sovereign_once and timeout is None:
            raise ValueError("Sovereign approval requires a bounded decision window")
        if native_action is not None or sovereign_once:
            tool_args = deepcopy(tool_args)
        always_ask = False
        if self._permission_store is not None:
            try:
                from .permissions import PermissionLevel

                level = await self._permission_store.get_permission(
                    feature_name,
                    tool_name,
                )
                # The inner key's own DENY decides as on main: nothing about
                # the declaration is read, so a failed read cannot turn it
                # into a request.
                declared = (
                    await self._read_declared_gate(feature_name, tool_name, on_behalf_of)
                    if on_behalf_of is not None and level != PermissionLevel.DENY
                    else None
                )
                always_ask = level == PermissionLevel.ALWAYS_ASK or (
                    declared is not None and declared.asks
                )
                if level == PermissionLevel.DENY or (declared is not None and declared.denies):
                    await self._permission_store.log_decision(
                        feature_name=feature_name,
                        tool_name=tool_name,
                        action=audit_action,
                        decision="auto_denied",
                        args_summary=summarize_args(tool_args, native_action=native_action, audit_action=audit_action),
                    )
                    logger.info(
                        "ApprovalQueue denied %s.%s from explicit policy",
                        feature_name,
                        tool_name,
                    )
                    return (False, "denied")
                if declared is not None and declared.grant is not None:
                    # Committed before the gate returns: a failed write raises
                    # into the fail-closed handler below and the call asks.
                    row_id = await self._permission_store.log_decision(
                        feature_name=feature_name,
                        tool_name=tool_name,
                        action=audit_action,
                        decision="tool_grant_allowed",
                        args_summary=summarize_args(tool_args, audit_action=audit_action),
                        grant=declared.grant,
                    )
                    if audit_evidence is not None:
                        audit_evidence.row_id = row_id
                    logger.info(
                        "ApprovalQueue allowed %s.%s on the grant %s",
                        feature_name,
                        tool_name,
                        declared.grant.key,
                    )
                    return (True, "tool_grant")
                # Global auto mode resolves ASK/SESSION to AUTO but leaves an
                # explicit ALLOW as ALLOW (#3503); both skip the human here,
                # and the audit row says which grant allowed the call.
                if not sovereign_once and not always_ask and self._permission_store.get_global_auto_mode() and level in (
                    PermissionLevel.AUTO,
                    PermissionLevel.ALLOW,
                ):
                    if level == PermissionLevel.ALLOW:
                        row_id = await self._permission_store.log_decision(
                            feature_name=feature_name,
                            tool_name=tool_name,
                            action=audit_action,
                            decision="auto_allowed",
                            args_summary=summarize_args(tool_args, native_action=native_action, audit_action=audit_action),
                        )
                    else:
                        row_id = await self._permission_store.log_decision(
                            feature_name=feature_name,
                            tool_name=tool_name,
                            action=audit_action,
                            decision="auto_mode_allowed",
                            user_choice="constitutional_honesty_unflagged",
                            args_summary=summarize_args(tool_args, native_action=native_action, audit_action=audit_action),
                        )
                    if audit_evidence is not None:
                        audit_evidence.row_id = row_id
                    logger.info(
                        "ApprovalQueue auto-mode approved %s.%s without prompting",
                        feature_name,
                        tool_name,
                    )
                    return (True, "auto")
            except Exception as e:
                # Fail CLOSED: a security gate must not auto-approve on a
                # store-read error. We cannot confirm the tool is NOT
                # ALWAYS_ASK, so assume it is — this skips the scoped
                # auto-approve path below and queues a human (#2056).
                if is_execution_control_error(e):
                    raise
                always_ask = True
                logger.warning(
                    "ApprovalQueue: failed to evaluate pre-approval policy for "
                    f"{feature_name}.{tool_name}: {e}",
                    exc_info=True,
                )
                if sovereign_once:
                    return (False, "policy_unavailable")

        # Scoped auto-approve allowlist. Runs AFTER the explicit DENY/AUTO
        # fast-path (so an operator DENY still hard-stops) and BEFORE a
        # human is queued. A match means the Sovereign pre-authorised this
        # exact pattern for this agent+repo; we write the full audit row
        # *before* returning so the invocation can never run silently.
        if not sovereign_once and native_action is None and self._auto_approve_policy is not None and not always_ask:
            try:
                from .permissions import PermissionLevel

                # The internal computer_use gate keys this call as
                # "computer_use.shell", but the permissions UI registers /
                # denies it under the canonical class name
                # "ComputerUseFeature.shell". An operator DENY on the
                # canonical key MUST still hard-stop the auto-approve path,
                # otherwise revocation is ineffective for the exact
                # commands being auto-approved (codex review P1, #1290).
                _alias = {"computer_use": "ComputerUseFeature"}
                _deny_keys = {feature_name}
                if feature_name in _alias:
                    _deny_keys.add(_alias[feature_name])
                _denied = False
                if self._permission_store is not None:
                    for _fk in _deny_keys:
                        if await self._permission_store.get_permission(
                            _fk, tool_name
                        ) == PermissionLevel.DENY:
                            _denied = True
                            break
                if _denied:
                    await self._permission_store.log_decision(
                        feature_name=feature_name,
                        tool_name=tool_name,
                        action=audit_action,
                        decision="auto_denied",
                        user_choice="canonical_deny",
                        args_summary=summarize_args(tool_args),
                    )
                    logger.info(
                        "ApprovalQueue: canonical DENY blocks auto-approve "
                        "for %s.%s", feature_name, tool_name,
                    )
                    return (False, "denied")

                agent_name = getattr(self._agent, "_agent_name", None)
                agent_did = getattr(self._agent, "did", None) or "anonymous"
                match = await self._auto_approve_policy.evaluate(
                    agent_name=agent_name,
                    feature_name=feature_name,
                    tool_name=tool_name,
                    tool_args=tool_args,
                )
                if match is not None and self._permission_store is not None:
                    audit_id = await self._permission_store.log_auto_approve(
                        agent_did=agent_did,
                        agent_name=agent_name,
                        feature_name=feature_name,
                        tool_name=tool_name,
                        command=match.command,
                        pattern=match.rule.pattern,
                        repo_scope=match.rule.repo_scope,
                        rule_source=match.rule.source,
                    )
                    row_id = await self._permission_store.log_decision(
                        feature_name=feature_name,
                        tool_name=tool_name,
                        action=audit_action,
                        decision="auto_approved",
                        user_choice=f"auto_approve:{match.rule.source}",
                        args_summary=summarize_args(tool_args),
                    )
                    if audit_evidence is not None:
                        audit_evidence.row_id = row_id
                    logger.info(
                        "ApprovalQueue auto-approved %s.%s for agent=%s "
                        "(audit_id=%s, source=%s)",
                        feature_name, tool_name, agent_name or "?",
                        audit_id, match.rule.source,
                    )
                    # The audit id rides the existing allowed_by
                    # "approval:<scope>" chain so the executing tool can
                    # finalize the real exit code once it returns.
                    return (True, f"auto_approve:{audit_id}")
            except Exception as e:  # Ordinary policy errors still reach human approval.
                if is_execution_control_error(e):
                    raise
                logger.warning(
                    "ApprovalQueue: auto-approve evaluation failed for "
                    f"{feature_name}.{tool_name}: {e}",
                    exc_info=True,
                )

        # Non-interactive guard (#2029). A tagged test instance is headless by
        # definition — driven via ``kestrel ask`` / the API, with no human
        # attached to answer the approval queue. If we reach this point the
        # request would block on ``resume_event`` indefinitely (the default
        # ``timeout`` is ``None`` = wait forever), wedging the agent's request
        # worker until restart. That is the exact #2029 hang: a single
        # ``spawn_agent`` call (ASK-gated) bricks the agent. Reaching here also
        # means global auto-mode is OFF — the AUTO fast-path above returns
        # before this — i.e. the operator did NOT opt this test instance into
        # non-interactive auto-approve (KESTREL_TEST_AUTO_APPROVE, #1936). Except
        # for exact loopback Kite benchmark consent, there is no approver: return an honest, non-blocking
        # ``no_approver`` result instead of queuing forever. Production /
        # sovereign agents (``is_test_instance`` falsy) are unaffected — their
        # Sovereign answers asynchronously via the Mews approval panel, so a
        # pending request legitimately stays open for them — UNLESS the caller
        # is non-interactive (``allow_blocking=False``, e.g. a scheduler tick,
        # #2111): there is no request/response cycle a Sovereign would answer in
        # that context, and blocking would wedge the background loop forever.
        non_interactive = not allow_blocking
        headless_test = bool(getattr(self._agent, "is_test_instance", False))
        kite_prepared = False
        if (
            headless_test and not non_interactive and always_ask
            and (feature_name, tool_name) == ("InferenceLeaseFeature", "inference_lease_acquire_prepared")
        ):
            from kestrel_sovereign.features.inference_lease.offer_evidence import claim_prepared_approval_queue

            kite_prepared = claim_prepared_approval_queue(self._agent, tool_args)
            if kite_prepared:
                timeout = 60.0 if timeout is None else min(timeout, 60.0)
                tool_args = deepcopy(tool_args)
                headless_test = False
        if non_interactive or headless_test:
            await self._persist_decision(
                feature_name=feature_name,
                tool_name=tool_name,
                tool_args=tool_args,
                approved=False,
                scope="no_approver",
                audit_action=audit_action,
                native_action=native_action,
            )
            logger.warning(
                "ApprovalQueue: %s.%s requires approval but no interactive "
                "approver is available (%s); returning non-blocking "
                "'no_approver' instead of queuing.",
                feature_name,
                tool_name,
                "non-interactive caller" if non_interactive else
                "headless test instance — set KESTREL_TEST_AUTO_APPROVE=1 to "
                "auto-approve ASK-level tools",
            )
            return (False, "no_approver")

        from kestrel_sovereign.agent.request_lifecycle import current_turn_cancel_token

        if approved_at_dispatch is not None:
            # A person approved this very call at its dispatch gate a moment
            # ago (#4821). Every check above ran as for any request; only a
            # second request, and the wait on that person, are skipped, and
            # so is the ``unanswered`` refusal below: the person just
            # answered. A turn stopped since then is refused as a request
            # raised after Stop is: not every feature's own
            # ``execute_as_subagent`` checks Stop before it acts. The row is
            # written before returning, so the call never runs unaudited.
            stop_requested = current_turn_cancel_token(self._agent)
            if stop_requested is not None and stop_requested():
                logger.info(
                    "ApprovalQueue: %s.%s was approved at its dispatch gate, but its "
                    "turn was stopped since; not running it",
                    feature_name,
                    tool_name,
                )
                await self._persist_decision(
                    feature_name=feature_name,
                    tool_name=tool_name,
                    tool_args=tool_args,
                    approved=False,
                    scope="stopped",
                    audit_action=audit_action,
                )
                return (False, "stopped")
            if self._permission_store is not None:
                row_id = await self._permission_store.log_decision(
                    feature_name=feature_name,
                    tool_name=tool_name,
                    action=audit_action,
                    decision="user_approved",
                    user_choice="approved_at_dispatch",
                    args_summary=summarize_args(tool_args, audit_action=audit_action),
                )
                if audit_evidence is not None:
                    audit_evidence.row_id = row_id
            logger.info(
                "ApprovalQueue: %s.%s was approved at its dispatch gate; not asking again",
                feature_name,
                tool_name,
            )
            return (True, "once")

        from kestrel_sovereign.agent.invocation import (
            approval_answered_since,
            current_invocation_id,
            current_unanswered_approval,
            record_approval_answered,
            record_unanswered_approval,
        )
        from kestrel_sovereign.llm.cancellation import wait_event_or_cancelled

        once_only = kite_prepared or sovereign_once
        channel = self._live_channel()
        request = ApprovalRequest(
            id=str(uuid4()),
            feature_name=feature_name,
            tool_name=tool_name,
            tool_args=tool_args,
            created_at=datetime.now(timezone.utc),
            timeout_seconds=timeout,
            audit_action=audit_action,
            native_action=native_action,
            invocation_id=current_invocation_id(),
            audit_evidence=audit_evidence,
            once_only=once_only,
            sovereign_once=sovereign_once,
        )
        offered = channel is not None and (channel.offers is None or channel.offers(request))
        # A channel must never reserve the interactive turn indefinitely. Keep
        # an existing finite native deadline for actions restricted to the UI.
        if channel is not None:
            if timeout is None or not math.isfinite(timeout):
                timeout = channel.lifetime_seconds
            elif offered:
                timeout = min(timeout, channel.lifetime_seconds)
            request.timeout_seconds = timeout

        # Who can answer this request. A timeout shows only that THEY are not
        # answering: a Sovereign-only request is hidden from every other
        # operator's pending list, and a request offered on a private channel
        # has that channel's shorter window (#4821 review).
        answerer = (
            "sovereign" if sovereign_once else "channel" if offered else "console"
        )
        # A request this approver could answer already waited its whole
        # window in this turn with no answer. Raising another would hold the
        # turn (and its conversation lock) for one more window that ends the
        # same way: a model that retries the refused call, or reaches for the
        # next gated one, did that 7 times in a row in #4821. Refused like
        # ``no_approver``: before queuing, audited, and not a user denial.
        unanswered = current_unanswered_approval(answerer)
        if unanswered is not None:
            await self._persist_decision(
                feature_name=feature_name,
                tool_name=tool_name,
                tool_args=tool_args,
                approved=False,
                scope="unanswered",
                audit_action=audit_action,
                native_action=native_action,
            )
            logger.warning(
                "ApprovalQueue: %s.%s requires approval, but approval request %s, "
                "which the same approver (%s) could answer, timed out earlier in "
                "this turn with no answer; not queuing another.",
                feature_name,
                tool_name,
                unanswered[:8],
                answerer,
            )
            return (False, "unanswered")

        # A request raised after its turn was stopped is not shown at all: it
        # would flash up and be withdrawn at the first poll.
        stop_requested = current_turn_cancel_token(self._agent)
        request.stop_requested = stop_requested
        if request.turn_stopped():
            return await self._withdraw_for_stop(request)
        deadline = (
            asyncio.get_running_loop().time() + timeout
            if timeout is not None and (once_only or channel is not None) else None
        )
        request.decision_deadline = deadline

        waited_from = asyncio.get_running_loop().time()
        self._pending[request.id] = request
        logger.info(
            f"Approval request queued: {request.id[:8]} "
            f"({feature_name}.{tool_name})"
        )

        # Wait for user decision or wall-clock timeout.
        #
        # Past behavior popped the request and emitted ``approval_withdrawn``
        # on every non-success exit path, including ``CancelledError`` —
        # which fires whenever the calling task dies (HTTP stream
        # dropped, agent loop torn down, user switched chat tabs in
        # the multi_agent). PR #877 reframed the user-facing message but
        # kept the underlying behavior: a slow user lost the chance
        # to decide. That was spackle.
        #
        # New invariant: only TIMEOUT removes the request. Cancellation
        # leaves it alive — the modal stays open, the user can decide
        # at their leisure, and ``submit_decision`` records the
        # outcome whenever the click finally lands. Stale entries are
        # reaped by ``sweep_stale`` (called from a periodic
        # background task or directly by tests).
        #
        # Stop is observed through the turn's token, not only through task
        # cancellation (#4821). A request raised inside a side-effecting tool
        # batch -- every model tool call, and every call a feature subagent
        # makes -- waits in a task Stop never cancels: the batch is joined to
        # completion first. Without the token the wait ran its full window
        # after a Stop, and so did every request the turn raised next.
        timed_out = False
        stopped = False
        local_error: BaseException | None = None
        try:
            try:
                if deadline is None:
                    await self._notify_request_added(request)
                    stopped = await asyncio.wait_for(
                        wait_event_or_cancelled(request.resume_event, stop_requested),
                        timeout=timeout,
                    )
                else:
                    # Time spent notifying a listener also consumes the approval
                    # window. An unresponsive SSE callback cannot extend it.
                    async with asyncio.timeout_at(deadline):
                        await self._notify_request_added(request)
                        stopped = await wait_event_or_cancelled(
                            request.resume_event, stop_requested
                        )

                # A decision can land after Stop and before the next poll,
                # this wait's or a private-channel prompt's. Stop wins; the
                # call does not run after its turn was stopped.
                if stop_requested is not None and stop_requested():
                    stopped = True
                if stopped:
                    return await self._withdraw_for_stop(request)

                if request.awaiter_error is not None:
                    raise request.awaiter_error

                approved = request.status == ApprovalStatus.APPROVED
                scope = request.user_decision or "once"
                # Only a person's decision shows the approver is answering. A
                # cancellation (a channel prompt that failed to send or
                # expired, a torn-down task) is no answer (#4821).
                if approved or (
                    request.status == ApprovalStatus.DENIED
                    and classify_denial(request.user_decision).is_user_denial
                ):
                    record_approval_answered(answerer, asyncio.get_running_loop().time())

                logger.info(
                    f"Approval request {request.id[:8]} resolved: "
                    f"{'approved' if approved else 'denied'} ({scope})"
                )

                return (approved, scope)

            except asyncio.TimeoutError as error:
                if is_execution_control_error(error):
                    request.status = ApprovalStatus.AWAITER_GONE
                    raise
                # A decision still being written when the window closed, or
                # one this approver gave another request meanwhile, shows they
                # are answering: only silence marks them unanswered.
                decided = request.status in (ApprovalStatus.APPROVED, ApprovalStatus.DENIED)
                request.status = ApprovalStatus.TIMEOUT
                timed_out = True
                if not decided and not approval_answered_since(answerer, waited_from):
                    record_unanswered_approval(answerer, request.id)
                logger.warning(
                    f"Approval request {request.id[:8]} timed out after {timeout}s"
                )
                await self._persist_decision(
                    feature_name=feature_name,
                    tool_name=tool_name,
                    tool_args=tool_args,
                    approved=False,
                    scope="timeout",
                    audit_action=audit_action,
                    native_action=native_action,
                )
                return (False, "timeout")

            except asyncio.CancelledError:
                if (stop_requested is not None and stop_requested()
                        and not request.resume_event.is_set()):
                    # Cancelled BY Stop: the turn is over, so the modal is
                    # withdrawn rather than left open for a call that can no
                    # longer run (#4821). Recorded, then re-raised.
                    stopped = True
                    await self._withdraw_for_stop(request)
                    raise
                # Calling task cancelled (HTTP stream dropped, browser
                # closed, user switched to a different agent in the
                # multi_agent). The user has not yet decided. Leave the
                # request in ``_pending`` so the modal stays interactive,
                # and re-raise without firing withdrawal — the modal must
                # NOT auto-close on us. Mark the request AWAITER_GONE so a
                # late ``submit_decision`` can tell the caller its click did
                # nothing for the orphaned in-flight call (#2558).
                # Clobber unconditionally: if a concurrent ``submit_decision``
                # already flipped to APPROVED/DENIED and is mid-persist, the
                # tool call itself is STILL dead — the persisted scope rule
                # benefits future calls, but this call is orphaned regardless
                # of who won the state-write race. ``submit_decision``'s
                # re-check-after-persist reads AWAITER_GONE and reports
                # ``awaiter_gone=True`` to the caller so the frontend prompts
                # a retry.
                request.status = ApprovalStatus.AWAITER_GONE
                logger.info(
                    f"Approval request {request.id[:8]} await cancelled; "
                    "request marked AWAITER_GONE — decision will still be "
                    "recorded but the tool call is orphaned"
                )
                raise

            except BaseException:
                request.status = ApprovalStatus.AWAITER_GONE
                raise

        except BaseException as error:
            local_error = error
            raise
        finally:
            cleanup_error = None
            try:
                # Ordinary requests remain visible after cancellation; the
                # isolated consent is meaningful only to its original waiter.
                withdrawn = request.once_only and request.status is ApprovalStatus.AWAITER_GONE
                if request.resume_event.is_set() or timed_out or withdrawn or stopped:
                    popped = self._pending.pop(request.id, None)
                else:
                    popped = None
                # Successful user-submit closes its own modal.
                # A successful channel decision already removed the queue entry.
                retired = request if request.channel_retirement else popped
                if (retired is not None and (timed_out or withdrawn or stopped or request.channel_retirement)
                        and self._on_request_withdrawn):
                    try:
                        # Dismissal is a separate UI notification after the decision.
                        async with asyncio.timeout(channel.lifetime_seconds if channel else None):
                            await self._on_request_withdrawn(
                                retired,
                                request.channel_retirement or (
                                    "timeout" if timed_out else "stopped" if stopped else "cancelled"
                                ),
                            )
                    except (ConnectionError, TimeoutError) as e:
                        if is_execution_control_error(e):
                            raise
                        logger.warning(
                            f"Failed to notify UI of approval withdrawal (network error): {e}",
                            exc_info=True,
                        )
                    except (TypeError, AttributeError) as e:
                        if is_execution_control_error(e):
                            raise
                        logger.warning(
                            f"Failed to notify UI of approval withdrawal (callback error): {e}",
                            exc_info=True,
                        )
                    except Exception as e:
                        if is_execution_control_error(e):
                            raise
                        logger.warning(
                            f"Failed to notify UI of approval withdrawal: {e}",
                            exc_info=True,
                        )
            except BaseException as error:  # noqa: BLE001 - compose original cleanup cancellation/control below
                cleanup_error = error
            decision_error = decision_cancellation = None
            # A disconnected caller leaves the UI submission as its independent
            # owner (#2558). Completed/expired callers must join a claimed
            # decision so its late native failure cannot escape their result.
            caller_withdrew = (isinstance(local_error, asyncio.CancelledError)
                               and not is_execution_control_error(local_error))
            if request.decision_operation is not None and not caller_withdrew:
                outcome = await request.decision_operation.observe(retain_cancellations=True)
                decision_error, decision_cancellation = outcome.error, outcome.cancellation
            terminal = execution_terminal_error(
                local_error, cleanup_error, decision_error, decision_cancellation,
                request.awaiter_error, retain_originals=True, isolate_control_originals=True,
            )
            request.awaiter_error = None
            if terminal is not None:
                raise terminal

    def _declared_tool_key(
        self, feature_name: str, tool_name: str, on_behalf_of: tuple[object, str],
    ) -> tuple[str, str] | None:
        """The declared tool's key, or None when the declaration does not bind (#4737).

        The key is derived from the live owner, never taken from the caller:
        the owner must be, by identity, a value in ``agent.features`` (its key
        there is the grant key's feature), the tool must be in the owner's own
        ``get_tools()``, and the gate must be in ``DECLARED_TOOL_GATES``.
        """
        owner, declared_tool = on_behalf_of
        features = getattr(self._agent, "features", None)
        owner_key = (
            next((key for key, feature in features.items() if feature is owner), None)
            if isinstance(features, dict)
            else None
        )
        if owner_key is None:
            refusal = "its owner is not a feature this agent has loaded"
        elif declared_tool not in {served.name for served in owner.get_tools()}:
            refusal = f"{owner_key} does not serve {declared_tool}"
        elif (
            feature_name, tool_name, owner_key,
            f"{type(owner).__module__}.{type(owner).__qualname__}", declared_tool,
        ) not in DECLARED_TOOL_GATES:
            refusal = "no ruling opted this gate in"
        else:
            return owner_key, declared_tool
        logger.warning(
            "ApprovalQueue: %s.%s declared %s, which grants nothing (%s); the gate asks",
            feature_name, tool_name, declared_tool, refusal,
        )
        return None

    async def _read_declared_gate(
        self, feature_name: str, tool_name: str, on_behalf_of: tuple[object, str],
    ) -> _DeclaredGate:
        """Read both keys of a declared inner gate (#4737, rv-4737-2 objections 1 to 3)."""
        from .permissions import (
            PermissionLevel,
            PermissionOrigin,
            ToolGrant,
        )

        tool_key = self._declared_tool_key(feature_name, tool_name, on_behalf_of)
        settings = await self._permission_store.permission_settings(feature_name, tool_name)
        tool_settings = (
            await self._permission_store.permission_settings(*tool_key) if tool_key is not None else []
        )
        levels = {setting.level for setting in (*settings, *tool_settings)}
        denies = PermissionLevel.DENY in levels
        asks = tool_key is None or PermissionLevel.ALWAYS_ASK in levels or None in levels
        if denies or asks:
            return _DeclaredGate(denies=denies, asks=asks, grant=None)
        granting = sorted(
            (
                setting for setting in tool_settings
                # Only a stored row carries an origin (PermissionSetting holds
                # a session override to None), so no session override grants.
                if setting.origin is PermissionOrigin.OPERATOR_EDIT
                and setting.level in (PermissionLevel.AUTO, PermissionLevel.ALLOW)
            ),
            key=lambda setting: setting.feature_name != tool_key[0],
        )
        grant = (
            ToolGrant(key=granting[0].key, level=granting[0].level.value, source=granting[0].origin.value)
            if granting
            else None
        )
        return _DeclaredGate(denies=False, asks=False, grant=grant)

    async def _withdraw_for_stop(self, request: ApprovalRequest) -> tuple[bool, str]:
        """Settle a pending request whose turn was stopped (#4821).

        The request is no longer answerable -- an approval would release a
        call that cannot run -- so it is marked STOPPED and audited here; the
        caller's ``finally`` removes it from the queue and withdraws the modal.
        A request whose turn was stopped before it was queued is settled here
        too, and never shown. So is one a decision reached after Stop: the
        decision's own audit row stays, and this one records that the call
        did not run.
        """
        request.status = ApprovalStatus.STOPPED
        request.user_decision = "stopped"
        logger.info(
            "Approval request %s (%s.%s) withdrawn: its turn was stopped",
            request.id[:8],
            request.feature_name,
            request.tool_name,
        )
        await self._persist_decision(
            feature_name=request.feature_name,
            tool_name=request.tool_name,
            tool_args=request.tool_args,
            approved=False,
            scope="stopped",
            audit_action=request.audit_action,
            native_action=request.native_action,
        )
        return (False, "stopped")

    async def _persist_decision(
        self,
        *,
        feature_name: str,
        tool_name: str,
        tool_args: Dict,
        approved: bool,
        scope: str,
        audit_action: str = "tool_execution",
        native_action: NativeActionContext | None = None,
        audit_evidence: ApprovalAuditEvidence | None = None,
    ) -> Optional[str]:
        """Persist the user's scope choice and write an audit row.

        Idempotent for the "once" case (no persistence). When ``scope`` is
        ``"session"`` or ``"always"``, the corresponding ``set_permission``
        call is recorded so the next invocation of this tool skips the
        popup. When the request was denied or timed out, no permission is
        set but the audit row still records the decision.

        This is the single home for scope-aware persistence — see #785.
        Callers (the security hook AND every direct ``approval_queue``
        caller in features like ``code_edit``, ``compute``, ``keys``,
        ``reflection``) all benefit without having to repeat the logic.
        """
        if native_action is not None and approved and scope != 'once':
            raise ValueError('Native actions accept only once approvals')
        if self._permission_store is None:
            return None

        # Lazy import: PermissionLevel lives next door but we keep the
        # import out of module-load to avoid a circular reference.
        from .permissions import PermissionLevel

        try:
            if approved and scope == "always":
                await self._permission_store.set_permission(
                    feature_name,
                    tool_name,
                    PermissionLevel.ALLOW,
                    scope="always",
                    reason="User approved with 'always' scope",
                    approval_prompt=True,
                )
            elif approved and scope == "session":
                await self._permission_store.set_permission(
                    feature_name,
                    tool_name,
                    PermissionLevel.ALLOW,
                    scope="session",
                    reason="User approved for this session",
                )
            # "once" / "denied" / "timeout" / "cancelled" → no permission row.

            # Audit every decision so operators can see what fired even when
            # nothing was persisted.
            if approved:
                decision = "user_approved"
            elif scope == "timeout":
                decision = "timeout"
            elif scope in ("cancelled", "cancelled_all"):
                decision = "user_cancelled"
            elif scope == "no_approver":
                # Headless/no-approver block (#2029) — emphatically NOT a
                # user denial. Audited distinctly so operators (and the Talon
                # verifier's classify_denial) never mislabel it as one.
                decision = "no_approver"
            elif scope in ("unanswered", "stopped"):
                # Neither is a decision anyone made (#4821): a request the
                # turn never raised, because an earlier one went unanswered,
                # and a request withdrawn because its turn was stopped.
                decision = scope
            else:
                decision = "user_denied"

            args_summary = summarize_args(tool_args, native_action=native_action, audit_action=audit_action)
            row_id = await self._permission_store.log_decision(
                feature_name=feature_name,
                tool_name=tool_name,
                action=audit_action,
                decision=decision,
                user_choice=scope,
                args_summary=args_summary,
            )
            if audit_evidence is not None:
                audit_evidence.row_id = row_id
        except Exception as e:
            # A persistence failure must not corrupt the user's decision.
            # Log loudly and let the caller report the exact persistence
            # failure while preserving the in-memory decision.
            if is_execution_control_error(e):
                raise
            logger.warning(
                "ApprovalQueue: failed to persist decision for "
                f"{feature_name}.{tool_name}: {e}",
                exc_info=True,
            )
            return str(e)
        return None

    @staticmethod
    def _log_decider(decider, approved: bool, scope: str, refusal: Optional[tuple[str, str]]) -> None:
        """One line per decision attempt, refused ones included (rv-security-routes-2 item 3)."""
        from kestrel_sovereign.auth import CallerContext
        from kestrel_sovereign.features.security.policy_authority import log_policy_decision

        log_policy_decision(
            decider if isinstance(decider, CallerContext) else None,
            gate="private_channel" if decider is PRIVATE_CHANNEL_TAP else "decider",
            action=f"{'approve' if approved else 'deny'}:{scope}",
            outcome="admitted" if refusal is None else "refused",
        )

    async def submit_channel_decision(self, request: ApprovalRequest, approved: bool) -> DecisionResult:
        """Resolve one live, ordinary tool request. Never grant a session rule or operator approval."""
        if (
            self._live_channel() is None
            or self._pending.get(request.id) is not request
            or request.status is not ApprovalStatus.PENDING
            or request.native_action is not None
            or request.sovereign_once or request.once_only
            or request.audit_action != "tool_execution"
        ):
            return DecisionResult(in_memory=False, persisted=False, error="Invalid channel request")
        with self.bind_channel(None):
            result = await self.submit_decision(
                request.id, approved, "once" if approved else "user_denied",
                operator_caller=PRIVATE_CHANNEL_TAP,
            )
            if result.in_memory:
                request.channel_retirement = "resolved"
            return result

    async def submit_decision(
        self,
        request_id: str,
        approved: bool,
        scope: str = "once",
        *,
        operator_caller,
    ) -> DecisionResult:
        """
        Submit a user's decision for a pending request.

        Called by the API when the user makes a decision in the UI.

        Args:
            request_id: ID of the pending request
            approved: Whether the user approved the request
            scope: Scope of approval - "once", "session", or "always"
            operator_caller: Who decided, required and never inferred: the
                approval route's HTTP caller, the caller who typed the
                command, or :data:`PRIVATE_CHANNEL_TAP`. ``None`` (the model
                calling a tool) is refused for every request. An operator may
                approve once or deny; a lasting approval needs the Sovereign.

        Returns:
            DecisionResult with ``in_memory=True`` when the pending request
            accepted the decision, and ``persisted=True`` only when the
            scope/audit persistence path completed or was unnecessary.
        """
        from kestrel_sovereign.features.security.policy_authority import (
            OWNER_DECISION_REQUIRED_CODE,
            SOVEREIGN_AUTHORITY_REQUIRED,
        )

        if self._channel_listener.get() is not None:
            # A chat command or model tool cannot approve itself or another turn.
            refusal = (OWNER_DECISION_REQUIRED_CODE, OWNER_DECISION_REQUIRED)
        else:
            refusal = _decider_refusal(operator_caller, approved, scope)
        self._log_decider(operator_caller, approved, scope, refusal)
        if refusal is not None:
            code, message = refusal
            return DecisionResult(in_memory=False, persisted=False, error=message, code=code)
        request = self._pending.get(request_id)
        if not request:
            logger.warning(f"Decision submitted for unknown request: {request_id}")
            return DecisionResult(
                in_memory=False,
                persisted=False,
                error="request not found or expired",
            )

        if request.native_action is not None and approved and scope != 'once':
            return DecisionResult(in_memory=False, persisted=False,
                                  error='Native actions accept only once approvals')
        if request.sovereign_once:
            from kestrel_sovereign.auth import CallerContext, caller_context_scope

            if not isinstance(operator_caller, CallerContext):
                return DecisionResult(in_memory=False, persisted=False,
                                      error="This approval requires the Sovereign",
                                      code=SOVEREIGN_AUTHORITY_REQUIRED)
            from kestrel_sovereign.security.host_authority import HostAuthorityError, require_sovereign_caller

            # Only the interactive approval endpoint supplies its own caller.
            # Inheriting the chat caller would let the agent approve itself.
            try:
                with caller_context_scope(operator_caller):
                    require_sovereign_caller("This approval")
            except HostAuthorityError as error:
                return DecisionResult(in_memory=False, persisted=False, error=str(error),
                                      code=SOVEREIGN_AUTHORITY_REQUIRED)
        if request.once_only and approved and scope != "once":
            return DecisionResult(in_memory=False, persisted=False,
                                  error=("This request accepts only once approvals"
                                         if request.sovereign_once
                                         else "Kite prepared offers accept only once approvals"))
        if request.once_only and (
            request.status is not ApprovalStatus.PENDING or request.decision_deadline is None
            or asyncio.get_running_loop().time() >= request.decision_deadline
        ):
            return DecisionResult(in_memory=False, persisted=False,
                                  error="Approval expired" if request.sovereign_once else "Kite approval expired")

        # Idempotency / CAS: a request that already has a decision must
        # not accept another one. Without this guard, callers that race
        # (UI double-click, polling responder ticking faster than the
        # awaiter's finally-block can pop _pending) silently overwrite
        # the user's first decision and inflate any per-call counters
        # downstream. The pop happens in request_approval()'s
        # finally-block on the awaiter's next scheduled tick — so the
        # request lingers in _pending for one or more event-loop
        # iterations after resume_event.set(), which is the exact race
        # window this guard closes.
        # AWAITER_GONE requests are still decidable: the awaiter died
        # (Cloud Run timeout / SSE disconnect / abort) but the request
        # was deliberately kept in ``_pending`` so a late click still
        # persists the scope rule for future calls. We accept it here,
        # but the in-flight call is orphaned — signal that via
        # ``awaiter_gone`` so the frontend can prompt a retry (#2558).
        awaiter_gone = request.status == ApprovalStatus.AWAITER_GONE
        if request.decision_operation is not None or (
            request.status != ApprovalStatus.PENDING and not awaiter_gone
        ):
            logger.warning(
                f"Decision submitted for already-decided request "
                f"{request_id[:8]} (status={request.status.value}); ignored"
            )
            return DecisionResult(
                in_memory=False,
                persisted=False,
                error=f"request already {request.status.value}",
            )

        request.status = ApprovalStatus.APPROVED if approved else ApprovalStatus.DENIED
        request.user_decision = scope
        self._resolved[request_id] = request
        if len(self._resolved) > 512:
            oldest = next(iter(self._resolved))
            self._resolved.pop(oldest, None)

        from kestrel_sovereign._async_ownership import (
            OwnedOperation,
            raise_owned_outcome,
        )

        request.decision_operation = OwnedOperation(
            self._persist_decision(
                feature_name=request.feature_name, tool_name=request.tool_name,
                tool_args=request.tool_args, approved=approved, scope=scope,
                audit_action=request.audit_action,
                native_action=request.native_action, audit_evidence=request.audit_evidence,
            ), retain_originals=True, name="approval-decision-persistence",
        )
        outcome = await request.decision_operation.observe(
            cancel_on_caller_cancellation=True, retain_cancellations=True,
        )
        if outcome.error is not None:
            request.awaiter_error = outcome.error
            request.status = ApprovalStatus.AWAITER_GONE
            request.resume_event.set()
            self._pending.pop(request_id, None)
            raise_owned_outcome(
                outcome, operation="approval decision persistence", retain_originals=True,
            )
        persist_error = outcome.result

        # Re-read status after the persist await: a concurrent awaiter
        # cancellation may have flipped PENDING → AWAITER_GONE while we
        # were persisting. Codex round-1 P0: without this refresh, a
        # late-approve-then-cancel race left ``awaiter_gone=False`` for
        # the caller (frontend never prompts a retry) and the request
        # stranded in ``_pending`` because the AWAITER_GONE pop branch
        # was skipped. A turn stopped meanwhile (#4821) withdrew the request
        # the same way: its call will never run.
        if not awaiter_gone and request.status in (
            ApprovalStatus.AWAITER_GONE, ApprovalStatus.TIMEOUT, ApprovalStatus.STOPPED,
        ):
            awaiter_gone = True

        if not awaiter_gone:
            request.resume_event.set()  # Unblock the waiting coroutine

        # Always pop — if a live awaiter beat us to it via its finally
        # block, this is a no-op; if the awaiter is dead, this is the
        # only cleanup path. Cheaper than trying to detect awaiter
        # liveness.
        self._pending.pop(request_id, None)

        logger.info(
            f"Decision submitted for {request_id[:8]}: "
            f"{'approved' if approved else 'denied'} ({scope})"
            f"{' [awaiter gone — call orphaned]' if awaiter_gone else ''}"
        )

        # Deliver the original completed decision before propagating observer
        # cancellation. Cancellation cannot undo successful persistence.
        raise_owned_outcome(
            outcome, operation="approval decision persistence", retain_originals=True,
        )
        return DecisionResult(
            in_memory=True,
            persisted=persist_error is None,
            error=persist_error,
            awaiter_gone=awaiter_gone,
        )

    def get_request(self, request_id: str) -> Optional[ApprovalRequest]:
        """
        Get a pending request by ID.

        Args:
            request_id: ID of the request

        Returns:
            ApprovalRequest if found, None otherwise
        """
        return self._pending.get(request_id) or self._resolved.get(request_id)

    def cancel_request(self, request_id: str) -> bool:
        """
        Cancel a pending request.

        Args:
            request_id: ID of the request to cancel

        Returns:
            True if the request was found and cancelled
        """
        request = self._pending.get(request_id)
        if not request:
            return False

        # An AWAITER_GONE request has no live waiter — its awaiter died and
        # left the request in ``_pending`` deliberately. Setting
        # ``resume_event`` would unblock nobody, and ``sweep_stale`` skips
        # entries whose event is set, so the request would linger forever.
        # Pop it ourselves instead. (#2558)
        awaiter_gone = request.status == ApprovalStatus.AWAITER_GONE
        request.status = ApprovalStatus.DENIED
        request.user_decision = "cancelled"
        if awaiter_gone:
            self._pending.pop(request_id, None)
        else:
            request.resume_event.set()

        logger.info(f"Request {request_id[:8]} cancelled")
        return True

    async def sweep_stale(
        self,
        older_than_seconds: float,
    ) -> int:
        """Remove pending requests older than ``older_than_seconds``.

        The cancellation-leaves-request-alive contract means
        ``_pending`` grows unboundedly when many agent tasks die
        before users decide. ``sweep_stale`` is the operator's
        cleanup primitive — call it on whatever cadence and cutoff
        makes sense for the deployment (e.g. hourly with a 24h
        cutoff). The cutoff is intentionally a required argument:
        there's no sensible default when individual requests carry
        no implicit deadline.

        Fires ``on_request_withdrawn(req, "timeout")`` for each
        reaped request so any still-mounted UI modal closes.

        Returns the number of requests removed.
        """
        now = datetime.now(timezone.utc)
        reaped: List[ApprovalRequest] = []
        for rid in list(self._pending.keys()):
            req = self._pending.get(rid)
            if req is None:
                continue
            if req.resume_event.is_set():
                # Decision already submitted — let the regular path
                # clean it up (we don't want to race with an awaiting
                # request_approval coroutine that's about to return).
                continue
            cutoff = older_than_seconds
            age = (now - req.created_at).total_seconds()
            if age >= cutoff:
                reaped.append(req)
                self._pending.pop(rid, None)
                req.status = ApprovalStatus.TIMEOUT
                req.user_decision = "timeout"
                req.resume_event.set()

        for req in reaped:
            logger.info(
                f"Sweeping stale approval request {req.id[:8]} "
                f"(age > {older_than_seconds}s)"
            )
            if self._on_request_withdrawn:
                try:
                    await self._on_request_withdrawn(req, "timeout")
                except Exception as e:
                    if is_execution_control_error(e):
                        raise
                    logger.warning(
                        f"Sweep withdrawal callback failed for "
                        f"{req.id[:8]}: {e}",
                    )

        return len(reaped)

    def cancel_all(self) -> int:
        """
        Cancel all pending requests.

        Returns:
            Number of requests cancelled
        """
        count = 0
        for request_id, request in list(self._pending.items()):
            # AWAITER_GONE requests have no live waiter to pop them — see
            # cancel_request. Pop them directly so they don't linger. (#2558)
            awaiter_gone = request.status == ApprovalStatus.AWAITER_GONE
            request.status = ApprovalStatus.DENIED
            request.user_decision = "cancelled_all"
            if awaiter_gone:
                self._pending.pop(request_id, None)
            else:
                request.resume_event.set()
            count += 1

        logger.info(f"Cancelled {count} pending requests")
        return count

    def set_callback(self, callback: Optional[OnRequestAddedCallback]) -> None:
        """
        Set or update the SSE callback.

        Args:
            callback: New callback function or None to disable
        """
        self._on_request_added = callback

    def __repr__(self) -> str:
        return f"ApprovalQueue(pending={self.pending_count})"

turn_scoped(
    "private_channel_approvals",
    variables=(ApprovalQueue._channel_listener,),
    capture=lambda _agent: ApprovalQueue._channel_listener.get(),
    bind=ApprovalQueue.bind_channel,
)
