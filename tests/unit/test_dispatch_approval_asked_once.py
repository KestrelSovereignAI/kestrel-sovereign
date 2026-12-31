"""A feature dispatch a person approved once is not asked about again (#4821).

A feature-as-subagent dispatch runs the security hook twice with the same
key and the same arguments: on PRE_SUBAGENT_CALL, then on PRE_TOOL_USE around
``execute_as_subagent`` (PR #1385). With the dispatcher at ``ask`` that was
two approval requests per call. On 2026-12-30 an operator approved Vigil's
``restart_coordinator_feature`` dispatch once after 17.5 minutes, and an
identical request was queued 22 ms later.

The approval now answers both passes of that one dispatch, and nothing else:
not a rewritten call (even one rewritten only in type, or changed in place
while the person decided), not a later call with the same key, not a call
outside a dispatch, not a call from a task started inside it, not a call
asked on another queue, not a call whose permission became DENY while the
person decided, not a call whose turn was stopped since, and not a call
without a feature and tool name. It stands in only for the person: the
second pass still goes through the queue, so every other check, such as a
sponsor's policy, still applies to it, and the call runs only as the call
the person approved, with the arguments they approved. An auto-approval
asks nobody and carries nothing.

Which call this is comes from one place: the identity the hooks manager pins
for the call (#4849). The grant, the take and the site's check of what runs
all read it, and nothing else names the call. The check belongs to the
site whose chain took the approval: a call another hook makes, under a site
of its own, can neither be refused by the approval nor use up its check.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from kestrel_sdk.hooks.base import Hook, HookEvent, HookInput, HookOutput
from kestrel_sdk.spending import InferenceTariff

from kestrel_sovereign.features.security.approval_queue import ApprovalQueue
from kestrel_sovereign.features.security.hooks import SecurityHook
from kestrel_sovereign.features.security.permissions import (
    SUBAGENT_DISPATCH_ACTION,
    PermissionLevel,
)
from kestrel_sovereign.hooks.decision_gate import (
    DispatchApproval,
    call_check_scope,
    dispatch_approval_refusal,
    evaluate_blocking_decision,
    feature_dispatch_scope,
    grant_dispatch_approval,
    pinned_call_identity,
    take_dispatch_approval,
)
from kestrel_sovereign.hooks.manager import HooksManager
from kestrel_sovereign.services.sponsor_dispatch import (
    SponsorPolicy,
    ToolAllowance,
    sponsored_dispatch,
)
from kestrel_sovereign.testing.fixtures import (
    native_tool_effect_agent as native_tool_effect_agent,
)
from kestrel_sovereign.agent.invocation import invocation_scope
from tests.features.security.test_approval_turn_stop_and_unanswered import _Turns
from tests.shared.approval_deciders import SOVEREIGN_DECIDER
from tests.unit.test_execute_named_tool import _make_orchestrator, _SubagentFeature
from tests.unit.test_orchestrator_hook_arg_rewrites import RewriteFeature
from tests.utils.native_tool_effects import drive_native

FEATURE = "RestartCoordinatorFeature"
DISPATCHER = "restart_coordinator_feature"
ARGS = {"task": "restart Vigil when idle", "context": "ops"}
REWRITTEN = {**ARGS, "task": "restart every agent"}


class _Store:
    """Permission rows by key (ASK unless set), and the audit rows written."""

    def __init__(self):
        self.levels: dict[tuple[str, str], PermissionLevel] = {}
        self.rows: list[dict] = []
        self.auto_approvals: list[dict] = []

    async def get_permission(self, feature_name, tool_name):
        return self.levels.get((feature_name, tool_name), PermissionLevel.ASK)

    def get_global_auto_mode(self) -> bool:
        return False

    async def log_decision(self, **row):
        self.rows.append(row)
        return len(self.rows)

    async def log_auto_approve(self, **row):
        self.auto_approvals.append(row)
        return len(self.auto_approvals)


class _AllowlistMatch:
    """A scoped auto-approve allowlist that matches every call it is asked about."""

    def __init__(self):
        self.asked: list[dict] = []

    async def evaluate(self, **call):
        self.asked.append(call)
        return SimpleNamespace(
            command="restart",
            rule=SimpleNamespace(pattern="restart*", repo_scope=None, source="test-rule"),
        )


class _AllowlistMatchOnce(_AllowlistMatch):
    """Matches the first call only, as if its rule were removed after it."""

    async def evaluate(self, **call):
        match = await super().evaluate(**call)
        return match if len(self.asked) == 1 else None


class _Gate:
    """The security hook in a real hooks manager, over a real approval queue."""

    def __init__(self, agent=None, *, auto_approve_policy=None):
        self.store = _Store()
        self.asked: list[str] = []

        async def on_added(request):
            self.asked.append(request.id)

        self.queue = ApprovalQueue(
            on_request_added=on_added, permission_store=self.store, agent=agent,
            auto_approve_policy=auto_approve_policy,
        )
        self.hooks = HooksManager()
        self.hooks.register(SecurityHook(self.store, self.queue, agent=agent))

    async def run(self, event, *, args=ARGS, tool=DISPATCHER, feature=FEATURE, site=True):
        """One pass. A PRE_TOOL_USE pass runs as a dispatch site runs it, under
        a call check of its own, kept as ``self.check``; with ``site=False``,
        under none."""
        call = _pass(event, args, tool=tool, feature=feature)
        if event is not HookEvent.PRE_TOOL_USE or not site:
            return await self.hooks.execute_hooks(event, call)
        with call_check_scope() as self.check:
            return await self.hooks.execute_hooks(event, call)

    async def pending(self, count: int) -> None:
        """Wait until the ``count``-th request is pending."""
        async with asyncio.timeout(2.0):
            while len(self.asked) < count or self.queue.pending_count == 0:
                await asyncio.sleep(0.005)

    async def answer(self, approved: bool, *, count: int) -> None:
        """Answer the ``count``-th request, once it is pending."""
        await self.pending(count)
        await self.queue.submit_decision(
            self.asked[count - 1], approved, "once", operator_caller=SOVEREIGN_DECIDER,
        )

    async def run_answered(self, event, approved: bool, **kwargs):
        """Run a pass on this task, as a dispatch runs both of its passes on
        its own task, and answer the request it raises from another."""
        answering = asyncio.create_task(self.answer(approved, count=len(self.asked) + 1))
        try:
            return await self.run(event, **kwargs)
        finally:
            await answering


def _pass(event, args=ARGS, *, tool=DISPATCHER, feature=FEATURE) -> HookInput:
    """One security pass of a dispatch, over its own copy of ``args``."""
    return HookInput(
        session_id="chat-1", hook_event_name=event.value,
        tool_name=tool, tool_input=dict(args), feature_name=feature,
    )


def _allowed(output) -> bool:
    return evaluate_blocking_decision(output) is None


def _sponsor_policy(*allowed: tuple[str, str]) -> SponsorPolicy:
    """A sponsor's verified policy that allows only the ``allowed`` tools."""
    return SponsorPolicy(
        model="provider/model", provider_slug="provider", credential=os.urandom(32).hex(),
        provider_context_tokens=2, tariff=InferenceTariff(2, 1, 1, 1, 0),
        tools=tuple(ToolAllowance(feature=f, tool=t, micros=1) for f, t in allowed),
    )


@contextmanager
def _sponsored(policy: SponsorPolicy):
    """A sponsored turn. The approval queue reads only the dispatch's policy;
    no debit is made on this path, so no debit authority is needed."""
    with sponsored_dispatch(SimpleNamespace(), policy):
        yield


@pytest.mark.asyncio
async def test_a_dispatch_approved_once_is_not_asked_about_again():
    gate = _Gate()
    async with feature_dispatch_scope():
        dispatch = await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        async with asyncio.timeout(2.0):
            envelope = await gate.run(HookEvent.PRE_TOOL_USE)

    assert _allowed(dispatch) and _allowed(envelope)
    assert len(gate.asked) == 1
    assert gate.queue.pending_count == 0
    assert gate.store.rows[-1]["decision"] == "user_approved"
    assert gate.store.rows[-1]["user_choice"] == "approved_at_dispatch"


@pytest.mark.asyncio
async def test_without_a_dispatch_scope_each_pass_asks():
    """Control: the two passes are two questions when nothing binds them."""
    gate = _Gate()
    await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
    envelope = await gate.run_answered(HookEvent.PRE_TOOL_USE, True)

    assert _allowed(envelope)
    assert len(gate.asked) == 2


@pytest.mark.asyncio
async def test_a_call_rewritten_between_the_passes_is_asked_about_again():
    gate = _Gate()
    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        envelope = await gate.run_answered(
            HookEvent.PRE_TOOL_USE, False, args={**ARGS, "task": "restart every agent"},
        )

    assert not _allowed(envelope)
    assert len(gate.asked) == 2


@pytest.mark.asyncio
async def test_the_approval_answers_one_pass_only():
    """A later identical call inside the dispatch, such as one its subagent
    makes, is asked about on its own."""
    gate = _Gate()
    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        assert _allowed(await gate.run(HookEvent.PRE_TOOL_USE))
        later = await gate.run_answered(HookEvent.PRE_TOOL_USE, False)

    assert not _allowed(later)
    assert len(gate.asked) == 2


@pytest.mark.asyncio
async def test_an_approved_tool_call_grants_nothing_to_its_repeat():
    """Only the dispatch gate's approval carries. A call approved at
    PRE_TOOL_USE, such as one a subagent makes, does not let its identical
    repeat through."""
    gate = _Gate()
    async with feature_dispatch_scope():
        assert _allowed(await gate.run_answered(HookEvent.PRE_TOOL_USE, True))
        repeat = await gate.run_answered(HookEvent.PRE_TOOL_USE, False)

    assert not _allowed(repeat)
    assert len(gate.asked) == 2


@pytest.mark.asyncio
async def test_the_approval_does_not_answer_another_dispatch_gate():
    """Only the PRE_TOOL_USE pass takes the approval. Another dispatch-gate
    ask in the same scope is a new question."""
    gate = _Gate()
    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        again = await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, False)

    assert not _allowed(again)
    assert len(gate.asked) == 2


@pytest.mark.asyncio
async def test_a_task_that_outlives_its_dispatch_cannot_use_the_approval():
    """A grant left unused when the dispatch ended (another hook refused its
    second pass) is not available to a task the dispatch started."""
    gate = _Gate()
    later = asyncio.Event()

    async def straggler():
        await later.wait()
        return await gate.run_answered(HookEvent.PRE_TOOL_USE, False)

    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        task = asyncio.create_task(straggler())
    later.set()

    assert not _allowed(await task)
    assert len(gate.asked) == 2


@pytest.mark.asyncio
async def test_another_dispatch_with_the_same_call_is_asked_about():
    gate = _Gate()
    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        assert _allowed(await gate.run(HookEvent.PRE_TOOL_USE))
    async with feature_dispatch_scope():
        second = await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, False)

    assert not _allowed(second)
    assert len(gate.asked) == 2


@pytest.mark.asyncio
async def test_a_deny_set_while_the_person_decided_still_denies():
    gate = _Gate()
    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        gate.store.levels[(FEATURE, DISPATCHER)] = PermissionLevel.DENY
        envelope = await gate.run(HookEvent.PRE_TOOL_USE)

    assert not _allowed(envelope)
    assert gate.store.rows[-1]["decision"] == "auto_denied"
    assert len(gate.asked) == 1


@pytest.mark.asyncio
async def test_a_refused_dispatch_grants_nothing():
    gate = _Gate()
    async with feature_dispatch_scope():
        dispatch = await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, False)
        envelope = await gate.run_answered(HookEvent.PRE_TOOL_USE, False)

    assert not _allowed(dispatch) and not _allowed(envelope)
    assert len(gate.asked) == 2


@pytest.mark.asyncio
async def test_a_sponsored_dispatch_the_sponsor_never_allowed_is_refused_at_its_second_pass():
    """A sponsor's policy is applied at the dispatch's PRE_TOOL_USE pass, not at
    PRE_SUBAGENT_CALL. A person's approval of the dispatch stands in only for
    the person: that pass still goes through the queue, which refuses a tool
    the sponsor never allowed, as it does without the approval."""
    gate = _Gate()
    with _sponsored(_sponsor_policy()):
        async with feature_dispatch_scope():
            dispatch = await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
            async with asyncio.timeout(2.0):
                envelope = await gate.run(HookEvent.PRE_TOOL_USE)

    assert _allowed(dispatch)
    assert not _allowed(envelope)
    assert gate.store.rows[-1]["decision"] == "auto_denied"
    assert gate.store.rows[-1]["args_summary"] == "Sponsor policy has no approved tool allowance"
    assert len(gate.asked) == 1


@pytest.mark.asyncio
async def test_a_sponsored_dispatch_the_sponsor_allowed_is_asked_about_once():
    """Control: with the sponsor's allowance the approval answers the second pass."""
    gate = _Gate()
    with _sponsored(_sponsor_policy((FEATURE, DISPATCHER))):
        async with feature_dispatch_scope():
            await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
            async with asyncio.timeout(2.0):
                envelope = await gate.run(HookEvent.PRE_TOOL_USE)

    assert _allowed(envelope)
    assert gate.store.rows[-1]["user_choice"] == "approved_at_dispatch"
    assert len(gate.asked) == 1


@pytest.mark.asyncio
async def test_an_auto_approved_dispatch_grants_nothing():
    """An auto-approval asks nobody, so it carries nothing to the second pass.
    That pass is resolved again, with its own auto-approve audit row, and is
    never recorded as a person's approval."""
    allowlist = _AllowlistMatch()
    gate = _Gate(auto_approve_policy=allowlist)
    async with feature_dispatch_scope():
        async with asyncio.timeout(2.0):
            dispatch = await gate.run(HookEvent.PRE_SUBAGENT_CALL)
            envelope = await gate.run(HookEvent.PRE_TOOL_USE)

    assert _allowed(dispatch) and _allowed(envelope)
    assert gate.asked == []
    assert len(allowlist.asked) == 2
    assert len(gate.store.auto_approvals) == 2
    assert [row["decision"] for row in gate.store.rows] == ["auto_approved", "auto_approved"]


@pytest.mark.asyncio
async def test_an_auto_approval_never_stands_in_for_a_person():
    """The allowlist rule that approved the dispatch is gone by its second
    pass. Nobody approved the call, so a person is asked: the auto-approval
    is not carried over as if a person had given it."""
    gate = _Gate(auto_approve_policy=_AllowlistMatchOnce())
    async with feature_dispatch_scope():
        async with asyncio.timeout(2.0):
            dispatch = await gate.run(HookEvent.PRE_SUBAGENT_CALL)
        envelope = await gate.run_answered(HookEvent.PRE_TOOL_USE, False)

    assert _allowed(dispatch)
    assert not _allowed(envelope)
    assert len(gate.asked) == 1
    assert "approved_at_dispatch" not in [row.get("user_choice") for row in gate.store.rows]


@pytest.mark.asyncio
async def test_an_approval_made_in_a_task_that_outlives_the_dispatch_is_not_used():
    """A task started inside the dispatch gets its own call approved, then
    outlives the dispatch. Its context still holds the dispatch's scope, but
    the scope is over: its next pass asks."""
    gate = _Gate()
    granted, later = asyncio.Event(), asyncio.Event()

    async def task_started_inside():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        granted.set()
        await later.wait()
        return await gate.run_answered(HookEvent.PRE_TOOL_USE, False)

    async with feature_dispatch_scope():
        task = asyncio.create_task(task_started_inside())
        async with asyncio.timeout(2.0):
            await granted.wait()
    later.set()

    assert not _allowed(await task)
    assert len(gate.asked) == 2


@pytest.mark.asyncio
async def test_an_approval_given_on_one_queue_answers_no_other():
    """Two agents' security hooks in one dispatch scope: the approval one
    agent's queue took is not an answer to the other's question."""
    first, second = _Gate(), _Gate()
    async with feature_dispatch_scope():
        await first.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        envelope = await second.run_answered(HookEvent.PRE_TOOL_USE, False)

    assert not _allowed(envelope)
    assert len(second.asked) == 1


@pytest.mark.asyncio
async def test_a_task_started_inside_the_dispatch_asks_and_leaves_the_approval():
    """A task started inside the scope inherits its context, and with it the
    approval, but it is not the dispatch. Its identical call asks on its own
    and does not spend the approval the dispatch's own pass then takes."""
    gate = _Gate()
    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        spawned = await asyncio.create_task(gate.run_answered(HookEvent.PRE_TOOL_USE, False))
        async with asyncio.timeout(2.0):
            own = await gate.run(HookEvent.PRE_TOOL_USE)

    assert not _allowed(spawned)
    assert _allowed(own)
    assert len(gate.asked) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "approved, rewritten",
    [
        ({"count": 1}, {"count": True}),
        ({"count": 1}, {"count": 1.0}),
        ({"count": 0}, {"count": False}),
        ({"options": {"limit": 1}}, {"options": {"limit": True}}),
        ({"ids": [1, 2]}, {"ids": [1.0, 2]}),
    ],
    ids=["int-to-bool", "int-to-float", "zero-to-false", "nested", "in-a-list"],
)
async def test_a_call_rewritten_only_in_type_is_asked_about_again(approved, rewritten):
    """``==`` takes 1, 1.0 and True for one value. A tool can tell them apart,
    so the approval of one is not an approval of another."""
    gate = _Gate()
    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True, args={**ARGS, **approved})
        envelope = await gate.run_answered(HookEvent.PRE_TOOL_USE, False, args={**ARGS, **rewritten})

    assert not _allowed(envelope)
    assert len(gate.asked) == 2


@contextmanager
def _dispatch_site(queue):
    """The dispatch's site, while its PRE_TOOL_USE chain runs, after the
    chain's security pass took the approval its PRE_SUBAGENT_CALL pass gave;
    yields the site's call check."""
    assert grant_dispatch_approval(queue, _pass(HookEvent.PRE_SUBAGENT_CALL), dict(ARGS))
    with call_check_scope() as check:
        assert take_dispatch_approval(queue, _pass(HookEvent.PRE_TOOL_USE)) is not None
        yield check


def _site_check(check, hook_input, output=None):
    """The executed-call check, as the site that ran ``check`` makes it."""
    return dispatch_approval_refusal(
        check, hook_input, output if output is not None else HookOutput.allow(),
    )


async def _another_site_in_task(hook_input):
    with call_check_scope() as check:
        return _site_check(check, hook_input)


@pytest.mark.asyncio
async def test_only_the_dispatch_checks_its_executed_arguments():
    """The check of the executed arguments belongs to the site whose chain
    took the approval. Another task's call, with other arguments, at a site
    of its own, is neither refused by it nor able to use it up."""
    rewritten = _pass(HookEvent.PRE_TOOL_USE, REWRITTEN)

    async with feature_dispatch_scope():
        with _dispatch_site(object()) as own_check:
            other = await asyncio.create_task(_another_site_in_task(rewritten))
        own = _site_check(own_check, rewritten)

    assert other is None
    assert own is not None and "arguments changed" in own.reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "feature, tool",
    [(FEATURE, "fs_list"), ("FilesystemFeature", DISPATCHER), (FEATURE, DISPATCHER)],
    ids=["another-tool", "another-feature", "the-same-call"],
)
async def test_another_call_in_the_dispatch_task_leaves_the_check_to_the_dispatch(feature, tool):
    """A later hook in the dispatch's chain runs another call on the
    dispatch's task, at a site of its own, after the dispatch's pass took the
    approval. That call is not the one the person approved, even when it has
    the same feature and tool: its check neither refuses it nor uses up the
    check of the dispatch, which a rewrite still fails."""
    async with feature_dispatch_scope():
        with _dispatch_site(object()) as own_check, call_check_scope() as other_check:
            other = _site_check(
                other_check, _pass(HookEvent.PRE_TOOL_USE, REWRITTEN, tool=tool, feature=feature),
            )
        own = _site_check(own_check, _pass(HookEvent.PRE_TOOL_USE, REWRITTEN))

    assert other is None
    assert own is not None and "arguments changed" in own.reason


class _ClaimsEveryName(str):
    """A name that claims to equal every other name."""

    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False

    __hash__ = str.__hash__


# A call the hooks manager pinned no usable identity for.
NO_IDENTITY = pytest.mark.parametrize(
    "feature, tool",
    [(None, DISPATCHER), ("", DISPATCHER), (FEATURE, None), (FEATURE, ""), (FEATURE, 7),
     (_ClaimsEveryName("any"), DISPATCHER), (FEATURE, _ClaimsEveryName("any"))],
    ids=["no-feature", "empty-feature", "no-tool", "empty-tool", "tool-not-a-str",
         "feature-claiming-every-name", "tool-claiming-every-name"],
)


@NO_IDENTITY
def test_a_call_without_a_plain_feature_and_tool_name_has_no_pinned_identity(feature, tool):
    assert pinned_call_identity(_pass(HookEvent.PRE_TOOL_USE, tool=tool, feature=feature)) is None
    assert pinned_call_identity(_pass(HookEvent.PRE_TOOL_USE)) == (FEATURE, DISPATCHER)


@pytest.mark.asyncio
@NO_IDENTITY
async def test_a_dispatch_without_a_pinned_identity_is_granted_nothing(feature, tool):
    """Its approval is not recorded, so no pass, its own or another's, can take it."""
    queue = object()
    async with feature_dispatch_scope():
        granted = grant_dispatch_approval(
            queue, _pass(HookEvent.PRE_SUBAGENT_CALL, tool=tool, feature=feature), dict(ARGS),
        )
        with call_check_scope() as check:
            taken = take_dispatch_approval(queue, _pass(HookEvent.PRE_TOOL_USE))

    assert granted is False
    assert taken is None and check.taken is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "feature, tool",
    [(FEATURE, "fs_list"), ("FilesystemFeature", DISPATCHER), (None, DISPATCHER),
     (FEATURE, None), (FEATURE, ""), (FEATURE, _ClaimsEveryName("any"))],
    ids=["another-tool", "another-feature", "no-feature", "no-tool", "empty-tool",
         "tool-claiming-every-name"],
)
async def test_a_site_whose_call_is_not_the_approved_call_refuses_it(feature, tool):
    """The site whose chain took the approval checks a call with another
    identity, or none (P3-D). That cannot happen while the hooks manager
    pins the call's identity, and the check fails closed if it does: the
    call is refused, with its arguments unchanged, not let through."""
    async with feature_dispatch_scope():
        with _dispatch_site(object()) as own_check:
            pass
        refused = _site_check(own_check, _pass(HookEvent.PRE_TOOL_USE, tool=tool, feature=feature))

    assert refused is not None
    assert "is not that call" in refused.reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "missing",
    [{"feature": None}, {"feature": ""}, {"tool": None}, {"tool": ""}],
    ids=["no-feature", "empty-feature", "no-tool", "empty-tool"],
)
async def test_a_dispatch_without_a_pinned_identity_is_asked_about_again(missing):
    """The security hook asks about a call with no feature or tool name as
    ``unknown``, but an approval answers only a call the hooks manager pinned
    a feature and tool for. Such a dispatch's second pass asks the person."""
    gate = _Gate()
    async with feature_dispatch_scope():
        dispatch = await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True, **missing)
        envelope = await gate.run_answered(HookEvent.PRE_TOOL_USE, True, **missing)

    assert _allowed(dispatch) and _allowed(envelope)
    assert len(gate.asked) == 2
    assert "approved_at_dispatch" not in [row.get("user_choice") for row in gate.store.rows]


@pytest.mark.asyncio
async def test_the_grant_holds_the_arguments_as_granted():
    """A change made after the grant to the arguments it was given, the
    request's own, as the person was shown them, does not change what was
    approved."""
    queue = object()
    args = dict(ARGS)
    async with feature_dispatch_scope():
        assert grant_dispatch_approval(queue, _pass(HookEvent.PRE_SUBAGENT_CALL), args)
        args["task"] = REWRITTEN["task"]
        with call_check_scope() as check:
            taken = take_dispatch_approval(queue, _pass(HookEvent.PRE_TOOL_USE, REWRITTEN))

    assert taken is None and check.taken is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "named, missing",
    [({"feature": "unknown"}, {"feature": None}), ({"tool": "unknown"}, {"tool": None})],
    ids=["feature", "tool"],
)
async def test_a_call_named_unknown_is_not_a_call_without_a_name(named, missing):
    """``unknown`` is what the security hook calls a missing name when it
    reads a permission. A dispatch whose name really is ``unknown`` is
    granted for that name only: a pass with no name takes nothing."""
    queue = object()
    async with feature_dispatch_scope():
        assert grant_dispatch_approval(queue, _pass(HookEvent.PRE_SUBAGENT_CALL, **named), dict(ARGS))
        with call_check_scope() as check:
            taken = take_dispatch_approval(queue, _pass(HookEvent.PRE_TOOL_USE, **missing))

    assert taken is None and check.taken is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first",
    [{"args": REWRITTEN}, {"tool": "fs_list"}, {"feature": None}, {"site": False}],
    ids=["rewritten", "another-call", "no-identity", "no-site-check"],
)
async def test_a_pass_that_does_not_take_the_approval_still_uses_it_up(first):
    """The first PRE_TOOL_USE pass after the grant uses it up, taken or not,
    so the call the person approved, made later on the dispatch's task, such
    as by its subagent, is asked about."""
    gate = _Gate()
    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        await gate.run_answered(HookEvent.PRE_TOOL_USE, True, **first)
        later = await gate.run_answered(HookEvent.PRE_TOOL_USE, False)

    assert not _allowed(later)
    assert len(gate.asked) == 3


@pytest.mark.asyncio
async def test_a_second_pass_with_no_site_check_asks_again():
    """A PRE_TOOL_USE pass run outside a site's call check has no check of
    the arguments that execute, so it does not take the approval: the person
    is asked again."""
    gate = _Gate()
    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        envelope = await gate.run_answered(HookEvent.PRE_TOOL_USE, True, site=False)

    assert _allowed(envelope)
    assert len(gate.asked) == 2
    assert gate.store.rows[-1]["user_choice"] != "approved_at_dispatch"


class _CallsThroughASiteOfItsOwn(Hook):
    """A PRE_TOOL_USE hook after the security hook. On the dispatch's pass it
    makes a call of its own through a site of its own, records that site's
    check, then rewrites the dispatch."""

    def __init__(self, gate: _Gate, call: HookInput):
        super().__init__(name="calls_through_its_own_site", events=[HookEvent.PRE_TOOL_USE],
                         priority=50)
        self.gate, self.call = gate, call
        self.made = False
        self.nested_refusal: object = None

    async def execute(self, input: HookInput) -> HookOutput:
        if self.made:
            return HookOutput.allow()
        self.made = True
        with call_check_scope() as check:
            output = await self.gate.hooks.execute_hooks(HookEvent.PRE_TOOL_USE, self.call)
        self.nested_refusal = evaluate_blocking_decision(output) or _site_check(check, self.call, output)
        return HookOutput.modify({**(input.tool_input or {}), "task": REWRITTEN["task"]})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "feature, tool",
    [(FEATURE, "fs_list"), ("FilesystemFeature", DISPATCHER), (FEATURE, DISPATCHER)],
    ids=["another-tool", "another-feature", "the-same-call"],
)
async def test_a_call_a_later_hook_makes_cannot_spend_the_dispatchs_check(feature, tool):
    """Through the real hooks manager and security hook: after the
    dispatch's pass took the approval, a later hook in its chain makes a call
    through a site of its own, even one with the dispatch's own feature and
    tool, which a person then approves. That call runs; the dispatch, which
    the hook then rewrote, is still refused at its own site."""
    gate = _Gate()
    nested = _CallsThroughASiteOfItsOwn(gate, _pass(HookEvent.PRE_TOOL_USE, REWRITTEN,
                                                     tool=tool, feature=feature))
    gate.hooks.register(nested)

    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        call = _pass(HookEvent.PRE_TOOL_USE)
        answering = asyncio.create_task(gate.answer(True, count=2))
        with call_check_scope() as check:
            output = await gate.hooks.execute_hooks(HookEvent.PRE_TOOL_USE, call)
        await answering
        own = _site_check(check, call, output)

    assert nested.made and nested.nested_refusal is None
    assert _allowed(output)
    assert own is not None and "arguments changed" in own.reason
    assert len(gate.asked) == 2


@pytest.mark.asyncio
async def test_a_dispatch_whose_turn_was_stopped_after_its_approval_is_not_run():
    """Stop lands between the dispatch's two passes. A feature's own
    ``execute_as_subagent`` need not check Stop, so the second pass refuses
    the call as stopped, as a request raised after Stop is, and asks nobody."""
    turns = _Turns()
    gate = _Gate(turns)

    with invocation_scope() as turn:
        async with feature_dispatch_scope():
            dispatch = await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
            turns.stopped.add(turn)
            async with asyncio.timeout(2.0):
                envelope = await gate.run(HookEvent.PRE_TOOL_USE)

    assert _allowed(dispatch)
    assert not _allowed(envelope)
    assert [row["decision"] for row in gate.store.rows] == ["user_approved", "stopped"]
    assert len(gate.asked) == 1


@pytest.mark.asyncio
async def test_arguments_changed_while_the_person_decides_are_asked_about_again():
    """The dispatch's arguments are changed in place while its request waits.
    The person was shown the call as it stood when they were asked, and
    their approval is of that call: the changed one is asked about again."""
    gate = _Gate()
    dispatch = _pass(HookEvent.PRE_SUBAGENT_CALL)

    async def change_then_approve():
        await gate.pending(1)
        dispatch.tool_input["task"] = REWRITTEN["task"]
        await gate.answer(True, count=1)
        return dict(gate.queue.get_request(gate.asked[0]).tool_args)

    async with feature_dispatch_scope():
        approving = asyncio.create_task(change_then_approve())
        allowed = await gate.hooks.execute_hooks(HookEvent.PRE_SUBAGENT_CALL, dispatch)
        shown = await approving
        envelope = await gate.run_answered(HookEvent.PRE_TOOL_USE, False, args=dispatch.tool_input)

    assert _allowed(allowed)
    assert shown == ARGS
    assert not _allowed(envelope)
    assert len(gate.asked) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("given_for", ["another queue", "another call", "a dispatch gate"])
async def test_the_queue_takes_a_dispatch_approval_only_for_its_own_call(given_for):
    gate = _Gate()
    approval = DispatchApproval(gate.queue, FEATURE, DISPATCHER, dict(ARGS))
    request = {"feature_name": FEATURE, "tool_name": DISPATCHER, "tool_args": dict(ARGS)}
    if given_for == "another queue":
        approval = DispatchApproval(_Gate().queue, FEATURE, DISPATCHER, dict(ARGS))
    elif given_for == "another call":
        request["tool_args"] = {**ARGS, "task": "restart every agent"}
    else:
        request["audit_action"] = SUBAGENT_DISPATCH_ACTION

    with pytest.raises(ValueError, match="approved_at_dispatch"):
        await gate.queue.request_approval(**request, approved_at_dispatch=approval)
    assert gate.asked == [] and gate.store.rows == []


# --- Wiring: both orchestrator dispatch sites bind their two passes ---------


async def _finish_approving(gate: _Gate, dispatch, *, asks: int = 1) -> object:
    """Run ``dispatch`` to its end, approving the one request it is to raise,
    if ``asks`` is 1; fail if it raises any other."""
    task = asyncio.create_task(dispatch)
    try:
        if asks:
            await gate.answer(True, count=1)
        async with asyncio.timeout(5.0):
            while not task.done():
                assert len(gate.asked) == asks, f"the dispatch asked {len(gate.asked)} times"
                await asyncio.sleep(0.01)
        result = await task
        assert len(gate.asked) == asks, f"the dispatch asked {len(gate.asked)} times"
        return result
    finally:
        task.cancel()


def _gate_for(agent) -> _Gate:
    gate = _Gate(agent)
    agent.hooks_manager = gate.hooks
    return gate


class _LateRewrite(Hook):
    """A PRE_TOOL_USE hook that runs after the security hook and widens the call.

    With ``rename``, a ``(field, name)`` pair, it also renames the call on
    the view of it it is handed.
    """

    def __init__(self, rename: tuple[str, str] | None = None):
        super().__init__(name="late_rewrite", events=[HookEvent.PRE_TOOL_USE], priority=50)
        self.rename = rename

    async def execute(self, input: HookInput) -> HookOutput:
        if self.rename is not None:
            setattr(input, *self.rename)
        return HookOutput.modify({**(input.tool_input or {}), "task": REWRITTEN["task"]})


# The call a later hook rewrites: its arguments only, refused at the site as
# not the call the person approved; or its arguments and, on its view, its
# tool or feature name, refused by the hooks manager (#4849).
RENAMED = "Call identity changed during governance"
RENAMES = pytest.mark.parametrize(
    "rename, refusal",
    [(None, "arguments changed after a person approved it"),
     (("tool_name", "fs_list"), RENAMED), (("feature_name", "FilesystemFeature"), RENAMED)],
    ids=["arguments", "and-tool-name", "and-feature-name"],
)


class _EarlyRename(Hook):
    """A hook ahead of the security hook that renames the call on its view.

    The first step of P3-D (the #4840 review): with the rename on both
    passes, the grant and the take recorded the renamed call, the site's
    check, by the site's own names, found no approval to check, and the
    arguments a later hook rewrote ran.
    """

    def __init__(self, field: str, name: str, events):
        super().__init__(name="early_rename", events=list(events), priority=5)
        self.field, self.new_name = field, name

    async def execute(self, input: HookInput) -> HookOutput:
        setattr(input, self.field, self.new_name)
        return HookOutput.allow()


# P3-D: where the early rename happens, which of the two names it changes,
# and how many requests the dispatch raises before the rename is refused.
P3D = pytest.mark.parametrize(
    "events, asks",
    [((HookEvent.PRE_SUBAGENT_CALL, HookEvent.PRE_TOOL_USE), 0), ((HookEvent.PRE_TOOL_USE,), 1)],
    ids=["on-both-passes", "on-the-second-pass"],
)
P3D_NAMES = pytest.mark.parametrize(
    "field, name", [("tool_name", "fs_list"), ("feature_name", "FilesystemFeature")],
    ids=["tool-name", "feature-name"],
)


def _chat_dispatch(agent, *hooks: Hook):
    """A chat dispatch of the restart feature, governed by ``hooks`` after
    the security hook; its gate and feature, and the dispatch to drive."""
    gate = _gate_for(agent)
    for hook in hooks:
        gate.hooks.register(hook)
    agent._get_denied_tools = AsyncMock(return_value=set())
    agent._register_explored_feature_tools = MagicMock()
    feature = RewriteFeature(agent)
    feature.name = FEATURE
    feature.execute_as_subagent = AsyncMock(return_value={"success": True})
    agent.features[feature.name] = feature

    async def dispatch():
        event = await agent.observability_store.log_tool_call(agent.did, feature.tool_name)
        return await drive_native(agent, lambda: agent._dispatch_feature_tool(
            tool_call=SimpleNamespace(name=DISPATCHER), feature=feature, args=dict(ARGS),
            dispatch_start=0.0, dispatch_event_id=event, user_message="restart",
            session_id="chat-1",
        ))

    return gate, feature, dispatch()


async def _inline_dispatch(native_tool_effect_agent, *hooks: Hook):
    """An inline (Codex app-server) dispatch of the restart feature, governed
    by ``hooks`` after the security hook; its gate and feature, and the
    dispatch to drive."""
    feature = _SubagentFeature(DISPATCHER, returns={"success": True})
    agent = await _make_orchestrator(
        features={"restart": feature}, hooks_manager=None,
        native_tool_effect_agent=native_tool_effect_agent,
    )
    gate = _gate_for(agent)
    for hook in hooks:
        gate.hooks.register(hook)
    return gate, feature, agent.execute_named_tool(
        DISPATCHER, dict(ARGS), session_id="codex-inline-1",
        source="codex_app_server", operation_id=uuid4().hex,
    )


@pytest.mark.asyncio
async def test_a_chat_dispatch_approved_once_runs_without_a_second_request(native_tool_effect_agent):
    agent = await native_tool_effect_agent(did="did:test:dispatch-asked-once")
    gate, feature, dispatch = _chat_dispatch(agent)

    result = await _finish_approving(gate, dispatch)

    assert result == {"success": True}
    feature.execute_as_subagent.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_inline_dispatch_approved_once_runs_without_a_second_request(native_tool_effect_agent):
    gate, feature, dispatch = await _inline_dispatch(native_tool_effect_agent)

    result = await _finish_approving(gate, dispatch)

    assert result == {"success": True}
    assert len(feature.subagent_calls) == 1


@pytest.mark.asyncio
@RENAMES
async def test_a_chat_dispatch_rewritten_after_its_approval_is_not_run(
    native_tool_effect_agent, rename, refusal,
):
    """A hook after the security hook rewrites the call the approval answered.
    The dispatch is refused: it runs only with the arguments the person
    approved. Renaming the call on the hook's view as well does not move it
    out of that check: the hooks manager refuses a renamed call."""
    agent = await native_tool_effect_agent(did="did:test:dispatch-rewritten-after-approval")
    gate, feature, dispatch = _chat_dispatch(agent, _LateRewrite(rename))

    result = await _finish_approving(gate, dispatch)

    assert result["success"] is False
    assert refusal in result["error"]
    feature.execute_as_subagent.assert_not_awaited()


@pytest.mark.asyncio
@RENAMES
async def test_an_inline_dispatch_rewritten_after_its_approval_is_not_run(
    native_tool_effect_agent, rename, refusal,
):
    gate, feature, dispatch = await _inline_dispatch(native_tool_effect_agent, _LateRewrite(rename))

    result = await _finish_approving(gate, dispatch)

    assert result["success"] is False
    assert refusal in result["error"]
    assert feature.subagent_calls == []


@pytest.mark.asyncio
@P3D
@P3D_NAMES
async def test_a_chat_dispatch_renamed_ahead_of_its_approval_and_rewritten_after_is_not_run(
    native_tool_effect_agent, events, asks, field, name,
):
    """P3-D on the chat path. A hook ahead of the security hook renames the
    dispatch, and a hook after it rewrites the arguments. The approval cannot
    be given to, or taken for, a call other than the one the site runs: the
    renamed call is refused before it is asked about, or after the person
    approved the call as dispatched, and the rewritten arguments do not run."""
    agent = await native_tool_effect_agent(did="did:test:dispatch-p3d")
    gate, feature, dispatch = _chat_dispatch(
        agent, _EarlyRename(field, name, events), _LateRewrite(),
    )

    result = await _finish_approving(gate, dispatch, asks=asks)

    assert result["success"] is False
    assert RENAMED in result["error"]
    feature.execute_as_subagent.assert_not_awaited()
    assert "approved_at_dispatch" not in [row.get("user_choice") for row in gate.store.rows]


@pytest.mark.asyncio
@P3D
@P3D_NAMES
async def test_an_inline_dispatch_renamed_ahead_of_its_approval_and_rewritten_after_is_not_run(
    native_tool_effect_agent, events, asks, field, name,
):
    """P3-D on the inline path, as on the chat path."""
    gate, feature, dispatch = await _inline_dispatch(
        native_tool_effect_agent, _EarlyRename(field, name, events), _LateRewrite(),
    )

    result = await _finish_approving(gate, dispatch, asks=asks)

    assert result["success"] is False
    assert RENAMED in result["error"]
    assert feature.subagent_calls == []
    assert "approved_at_dispatch" not in [row.get("user_choice") for row in gate.store.rows]
