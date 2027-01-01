"""
Kestrel Security - Security Hook Implementation.

This module provides the SecurityHook that intercepts tool execution
and enforces permission policies.
"""

import logging
from copy import deepcopy
from typing import Optional

from kestrel_sdk.hooks.base import Hook, HookEvent, HookInput, HookOutput
from kestrel_sovereign.hooks.decision_gate import (
    begin_host_approval,
    grant_dispatch_approval,
    take_dispatch_approval,
)
from kestrel_sovereign.agent.turn_lifecycle import current_turn_is_signal_driven
from kestrel_sovereign.features.security.permissions import (
    SUBAGENT_DISPATCH_ACTION,
    PermissionLevel,
    PermissionStore,
)
from kestrel_sovereign.features.security.approval_queue import (
    ApprovalQueue,
    classify_denial,
)
from kestrel_sovereign.features.security.args_summary import (
    mask_sensitive,
    summarize_args,
)

logger = logging.getLogger(__name__)

# Session ids that identify a NON-INTERACTIVE hook invocation — a background
# context with no human attached to the approval queue. An ASK-gated tool in
# one of these contexts must resolve to a non-blocking no_approver denial rather
# than queue-and-wait forever (which would wedge the background loop, #2111).
# The scheduler tags every tick with session_id="scheduler"
# (features/scheduler/feature.py); test_scheduler_ask_gate pins that agreement.
#
# A feature's lifecycle hooks (``on_agent_ready`` and friends) are the other
# such context, and until #3280 had no id of their own. The first feature to
# call a governed tool from one — defining its own workflow at ready time —
# queued an approval on any agent whose workflow tools sit at the default ASK,
# and awaited it with no timeout. That hook runs before the host serves HTTP,
# so boot never finished, and the Approvals surface that could have answered
# it is served by the server that never started. The only way out was to
# borrow the scheduler's id, which would have filed every such call in the
# audit log as a scheduler tick. This is a public contract: a feature calling
# ``execute_named_tool`` from a lifecycle hook passes this session id.
FEATURE_LIFECYCLE_SESSION_ID = "feature-lifecycle"
MCP_TASK_SERVICE_SESSION_ID = 'mcp-task-service'
NON_INTERACTIVE_SESSION_IDS = frozenset({"scheduler", FEATURE_LIFECYCLE_SESSION_ID, MCP_TASK_SERVICE_SESSION_ID})


def reserved_session_id(session_id: object) -> Optional[str]:
    """The reserved non-interactive id ``session_id`` names, or ``None``.

    Membership in :data:`NON_INTERACTIVE_SESSION_IDS` asserts that no human is
    attached, so only the code paths that own those ids may present one. A
    request door asks this before it adopts a caller's ``session_id``: a chat
    caller who sent ``"scheduler"`` had every ASK-gated tool in the turn
    refused with "no interactive approver" and the turn's history filed under
    the reserved label (#3284).

    Surrounding whitespace is ignored, so a padded reserved id is refused
    too. The turn lifecycle keeps a session key exactly as given (#3875), but
    readers that trim one, such as the session span attributes, would still
    show a padded value as the bare reserved label.
    """
    if not isinstance(session_id, str):
        return None
    candidate = session_id.strip()
    return candidate if candidate in NON_INTERACTIVE_SESSION_IDS else None


class SecurityHook(Hook):
    """
    PreToolUse hook that checks permissions and queues for approval.

    This hook runs before any tool execution and:
    1. Checks the permission level for the tool
    2. Allows/denies based on stored policy
    3. Queues for user approval if level is ASK
    4. Logs the decision to the audit log

    Example:
        hook = SecurityHook(permission_store, approval_queue)
        manager.register(hook)

        # Now all tool executions go through the security check
    """

    def __init__(
        self,
        permission_store: PermissionStore,
        approval_queue: ApprovalQueue,
        priority: int = 10,  # Run early in hook chain
        *, agent=None,
    ):
        """
        Initialize the security hook.

        Args:
            permission_store: Store for permission policies
            approval_queue: Queue for pending approvals
            priority: Hook priority (default 10, runs early)
        """
        super().__init__(
            name="security_guard",
            events=[HookEvent.PRE_TOOL_USE, HookEvent.PRE_SUBAGENT_CALL],
            priority=priority,
            # SecurityHook blocks on human input. The hook manager
            # MUST NOT wrap its execute() in ``asyncio.wait_for`` —
            # that would cancel the queue's await before the user
            # could click. Was the actual driver of the "modal
            # disappears in ~5 seconds" bug: Hook.timeout defaulted
            # to 5s, and the manager's wait_for ran on every hook.
            # Setting awaits_user_input=True moves the lifecycle
            # bound off the hook timer and onto the approval queue
            # itself (which has its own staleness sweep).
            awaits_user_input=True,
        )
        self.permission_store = permission_store
        self.approval_queue = approval_queue
        self.agent = agent

    async def execute(self, input: HookInput) -> HookOutput:
        """
        Check permissions and enforce policy.

        Args:
            input: HookInput with tool/feature context

        Returns:
            HookOutput with permission decision
        """
        feature_name = input.feature_name or "unknown"
        tool_name = input.tool_name or "unknown"

        logger.debug(f"Security check: {feature_name}.{tool_name}")

        # Get current permission level
        level = await self.permission_store.get_permission(feature_name, tool_name)

        # Prepare args summary for audit log (truncate for privacy)
        args_summary = summarize_args(input.tool_input, native_action=input.native_action)

        # This hook runs on PRE_SUBAGENT_CALL as well as PRE_TOOL_USE. Both
        # used to write "tool_execution", which made a feature-as-subagent
        # DISPATCH — an envelope carrying the requested task text — look
        # exactly like a tool that actually ran (#3107). Record which one this
        # is, so a reader can tell a request from an action.
        audit_action = (
            SUBAGENT_DISPATCH_ACTION
            if input.hook_event_name == HookEvent.PRE_SUBAGENT_CALL.value
            else "tool_execution"
        )

        # A dispatch's PRE_TOOL_USE pass repeats the question its
        # PRE_SUBAGENT_CALL pass asked. Taken by this pass whatever the level,
        # so a grant never outlives the pass it was made for, and matched on
        # the identity the hooks manager pinned on this view, never on the
        # names above: a call with no feature or tool name is asked about
        # again (#4821).
        approved_at_dispatch = (
            take_dispatch_approval(self.approval_queue, input)
            if input.hook_event_name == HookEvent.PRE_TOOL_USE.value
            else None
        )

        audit_evidence = None
        if input.hook_event_name == HookEvent.PRE_TOOL_USE.value:
            from kestrel_sovereign.features.computer_use import ComputerUseFeature

            if feature_name in (ComputerUseFeature.__name__, ComputerUseFeature.tool_name):
                audit_evidence = begin_host_approval(self.approval_queue, tool_name)
                if audit_evidence is not None and self.agent is not None and hasattr(self.agent, "_raw_storage"):
                    from kestrel_sovereign.constitution.grants import resolve_amendment_ix_grants

                    audit_evidence.grant = resolve_amendment_ix_grants(self.agent)
        if level == PermissionLevel.ALLOW:
            row_id = await self.permission_store.log_decision(
                feature_name=feature_name,
                tool_name=tool_name,
                action=audit_action,
                decision="auto_allowed",
                args_summary=args_summary,
            )
            if audit_evidence is not None:
                audit_evidence.row_id = row_id
            logger.debug(f"Auto-allowed: {feature_name}.{tool_name}")
            return HookOutput.allow(f"Auto-approved: {feature_name}.{tool_name}")

        if level == PermissionLevel.AUTO:
            row_id = await self.permission_store.log_decision(
                feature_name=feature_name,
                tool_name=tool_name,
                action=audit_action,
                decision="auto_mode_allowed",
                user_choice="constitutional_honesty_unflagged",
                args_summary=args_summary,
            )
            if audit_evidence is not None:
                audit_evidence.row_id = row_id
            logger.info(
                "Auto mode approved %s.%s after earlier policy hooks did not block",
                feature_name,
                tool_name,
            )
            return HookOutput.allow(
                "Auto mode approved after constitutional/honesty checks did not flag: "
                f"{feature_name}.{tool_name}"
            )

        if level == PermissionLevel.DENY:
            await self.permission_store.log_decision(
                feature_name=feature_name,
                tool_name=tool_name,
                action=audit_action,
                decision="auto_denied",
                args_summary=args_summary,
            )
            logger.info(f"Auto-denied: {feature_name}.{tool_name}")
            return HookOutput.deny(f"Blocked by policy: {feature_name}.{tool_name}")

        if level in (
            PermissionLevel.ASK,
            PermissionLevel.ALWAYS_ASK,
            PermissionLevel.SESSION,
        ):
            # Queue for approval and wait.  As of #785 the queue itself
            # owns scope persistence and audit-row writes — we just need
            # to translate the (approved, scope) result into a HookOutput.
            # This used to live here, but every direct ``request_approval``
            # caller (code_edit, compute, keys, reflection.*) was missing
            # it, so the responsibility moved into the queue where every
            # caller benefits.
            logger.info(f"Requesting approval: {feature_name}.{tool_name}")

            # A non-interactive caller (e.g. a scheduler tick) has no human to
            # answer the queue; ask the queue not to block-and-wait forever but
            # to return a non-blocking no_approver denial instead (#2111).
            #
            # Signal-driven turns hold the conversation lock (#3439). Only a
            # live owner-channel waiter for this exact signal can answer here.
            signal_driven = current_turn_is_signal_driven()
            allow_blocking = (
                input.session_id not in NON_INTERACTIVE_SESSION_IDS
                and (not signal_driven or ApprovalQueue.has_interactive_channel(
                    self.approval_queue, input.session_id
                ))
            )
            # What a dispatch gate's person is shown, and what their ``once``
            # then approves, is the call as it stood when they were asked: a
            # change made to the arguments in place while they decide is not
            # approved by their answer (#4821).
            asked_args = (
                deepcopy(input.tool_input or {})
                if input.hook_event_name == HookEvent.PRE_SUBAGENT_CALL.value
                else input.tool_input or {}
            )
            approved, scope = await self.approval_queue.request_approval(
                feature_name=feature_name,
                tool_name=tool_name,
                tool_args=asked_args,
                allow_blocking=allow_blocking,
                **({"audit_evidence": audit_evidence} if audit_evidence is not None else {}),
                # The queue writes audit rows on paths this hook never
                # returns through, so it needs the same fact. Without this the
                # ASK path — which is the DEFAULT for the feature-as-subagent
                # dispatcher — kept writing "tool_execution" and the exclusion
                # in security_audit_search missed exactly the case it was
                # added for (#3107 review round 2 fixed one door, not both).
                audit_action=audit_action,
                **({'native_action': input.native_action} if input.native_action is not None else {}),
                # A person approved this very call at its dispatch gate a
                # moment ago (#4821). The queue still applies every check it
                # applies to any request, and skips only asking them again.
                **({"approved_at_dispatch": approved_at_dispatch} if approved_at_dispatch is not None else {}),
            )

            if not approved:
                # Branch on the denial provenance — only an explicit human deny
                # is a user denial (#1542). classify_denial is the shared source
                # of truth so this hook and the direct queue consumers
                # (ComputeFeature, KeysFeature, …) can't drift.
                denial = classify_denial(scope)

                # Headless test instance with no one to answer the queue
                # (#2029). The queue short-circuited rather than blocking
                # forever; surface an honest, non-blocking "requires approval /
                # no approver available" denial instead of mislabeling it as a
                # user denial. This is what keeps a single spawn_agent call
                # from wedging the agent's request worker until restart.
                if scope == "no_approver":
                    logger.warning(
                        "No interactive approver for %s.%s; returning "
                        "requires-approval (non-blocking).",
                        feature_name,
                        tool_name,
                    )
                    if signal_driven:
                        reason = (
                            "this turn was started by a signal (an A2A task "
                            "or a wake), so no operator is in its "
                            "conversation to grant it"
                        )
                    elif not allow_blocking:
                        reason = (
                            f"this is a non-interactive call (session "
                            f"'{input.session_id}'), so no operator is "
                            "attached to grant it"
                        )
                    else:
                        reason = (
                            "this is a headless/test instance with no "
                            "interactive approver; enable non-interactive "
                            "approval (KESTREL_TEST_AUTO_APPROVE=1) or run "
                            "with an attached approver"
                        )
                    return HookOutput.deny(
                        f"{feature_name}.{tool_name} requires operator "
                        f"approval and was not run: {reason}. The request was "
                        "not queued. Tell whoever asked that operator approval "
                        f"is required for {feature_name}.{tool_name}."
                    )
                if denial.is_user_denial:
                    logger.info(f"User denied: {feature_name}.{tool_name}")
                    return HookOutput.deny(f"User denied: {feature_name}.{tool_name}")
                logger.info(
                    "Not approved (%s): %s.%s",
                    denial.reason,
                    feature_name,
                    tool_name,
                )
                return HookOutput.deny(denial.refusal(f"{feature_name}.{tool_name}"))

            logger.info(f"User approved ({scope}): {feature_name}.{tool_name}")
            # Only a person's ``once`` answers the dispatch's second pass. An
            # auto-approval asks nobody, and the second pass resolves it again
            # with its own audit row; "session" and "always" were saved as
            # ALLOW before the answer was released (#4821).
            if input.hook_event_name == HookEvent.PRE_SUBAGENT_CALL.value and scope == "once":
                grant_dispatch_approval(self.approval_queue, input, asked_args)
            return HookOutput.allow(f"User approved: {scope}")

        # Fallback: allow
        return HookOutput.allow()

    def _mask_sensitive(self, data: dict) -> dict:
        """Mask potentially sensitive values in arguments.

        Delegates to the shared
        :func:`kestrel_sovereign.features.security.args_summary.mask_sensitive`.
        """
        return mask_sensitive(data)

    def __repr__(self) -> str:
        return f"SecurityHook(name={self.name}, priority={self.priority})"
