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
import logging
import os
from contextlib import contextmanager
from contextvars import copy_context
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from kestrel_sdk.hooks.base import Hook, HookEvent, HookInput, HookOutput, PermissionDecision
from kestrel_sdk.spending import InferenceTariff

from kestrel_sovereign.execution_custody import ExecutionAuthorityError

from kestrel_sovereign.features.security.approval_queue import ApprovalQueue
from kestrel_sovereign.features.security.hooks import SecurityHook
from kestrel_sovereign.features.security.permissions import (
    SUBAGENT_DISPATCH_ACTION,
    PermissionLevel,
)
from kestrel_sovereign.hooks.decision_gate import (
    DispatchApproval,
    arguments_refusal,
    call_check_scope,
    decided_tool_input,
    dispatch_approval_refusal,
    evaluate_blocking_decision,
    feature_dispatch_scope,
    grant_dispatch_approval,
    pinned_call_identity,
    same_arguments,
    take_dispatch_approval,
)
from kestrel_sovereign.hooks.manager import HooksManager, governing_call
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
        self.reads: list[tuple] = []
        self.rows: list[dict] = []
        self.auto_approvals: list[dict] = []

    async def get_permission(self, feature_name, tool_name):
        self.reads.append((feature_name, tool_name))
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
        with call_check_scope(call) as self.check:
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "approved, rewritten",
    [
        (ARGS, {**ARGS, "deadline": "now"}),
        (ARGS, {"task": ARGS["task"]}),
        ({**ARGS, "ids": [1]}, {**ARGS, "ids": [1, 2]}),
        ({**ARGS, "ids": [1, 2]}, {**ARGS, "ids": [1]}),
    ],
    ids=["argument-added", "argument-dropped", "item-added", "item-dropped"],
)
async def test_a_call_with_an_entry_added_or_dropped_between_the_passes_is_asked_about_again(
    approved, rewritten,
):
    """Every entry the approved call had, and no other. An argument or a list
    item added to the call is not something the person approved, and one
    dropped makes it another call."""
    assert same_arguments(approved, rewritten) is False
    assert same_arguments(rewritten, approved) is False
    gate = _Gate()
    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True, args=approved)
        envelope = await gate.run_answered(HookEvent.PRE_TOOL_USE, False, args=rewritten)

    assert not _allowed(envelope)
    assert len(gate.asked) == 2


@contextmanager
def _dispatch_site(queue, site=None):
    """The dispatch's site, its own input ``site``, while its call check is
    open, after its chain's security pass, handed a view of the call, took
    the approval the PRE_SUBAGENT_CALL pass gave; yields the site's input and
    its call check."""
    site = site if site is not None else _pass(HookEvent.PRE_TOOL_USE)
    assert grant_dispatch_approval(queue, _pass(HookEvent.PRE_SUBAGENT_CALL), dict(ARGS))
    with call_check_scope(site) as check:
        with governing_call(site):
            assert take_dispatch_approval(queue, _pass(HookEvent.PRE_TOOL_USE)) is not None
        yield site, check


def _site_check(check, hook_input, output=None):
    """The executed-call check, as the site that ran ``check`` makes it: of
    its one snapshot of the arguments its chain decided on."""
    output = output if output is not None else HookOutput.allow()
    return dispatch_approval_refusal(check, hook_input, decided_tool_input(hook_input, output))


async def _another_site_in_task(hook_input):
    with call_check_scope(hook_input) as check:
        return _site_check(check, hook_input)


@pytest.mark.asyncio
async def test_a_site_whose_chain_decided_no_arguments_refuses_an_approval_of_none():
    """A dispatch approved with no arguments was approved as an empty object.
    A chain that decided no arguments at all (``None``) did not decide that
    call, and the site runs and records only what its chain decided: the
    check refuses it, and does not read ``None`` as an empty object."""
    queue = object()
    async with feature_dispatch_scope():
        assert grant_dispatch_approval(queue, _pass(HookEvent.PRE_SUBAGENT_CALL, {}), {})
        site = _pass(HookEvent.PRE_TOOL_USE, {})
        with call_check_scope(site) as check:
            with governing_call(site):
                assert take_dispatch_approval(queue, _pass(HookEvent.PRE_TOOL_USE, {})) is not None
            refusal = dispatch_approval_refusal(check, site, None)

    assert refusal is not None and "arguments changed" in refusal.reason


@pytest.mark.asyncio
async def test_only_the_dispatch_checks_its_executed_arguments():
    """The check of the executed arguments belongs to the site whose chain
    took the approval. Another task's call, with other arguments, at a site
    of its own, is neither refused by it nor able to use it up."""
    async with feature_dispatch_scope():
        with _dispatch_site(object()) as (site, own_check):
            other = await asyncio.create_task(
                _another_site_in_task(_pass(HookEvent.PRE_TOOL_USE, REWRITTEN)))
            site.tool_input = dict(REWRITTEN)
            own = _site_check(own_check, site)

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
        with _dispatch_site(object()) as (site, own_check):
            other_call = _pass(HookEvent.PRE_TOOL_USE, REWRITTEN, tool=tool, feature=feature)
            with call_check_scope(other_call) as other_check:
                other = _site_check(other_check, other_call)
            site.tool_input = dict(REWRITTEN)
            own = _site_check(own_check, site)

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
        site = _pass(HookEvent.PRE_TOOL_USE)
        with call_check_scope(site) as check, governing_call(site):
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
    site = _pass(HookEvent.PRE_TOOL_USE, tool=tool, feature=feature)
    async with feature_dispatch_scope():
        with _dispatch_site(object(), site) as (site, own_check):
            refused = _site_check(own_check, site)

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
        site = _pass(HookEvent.PRE_TOOL_USE, REWRITTEN)
        with call_check_scope(site) as check, governing_call(site):
            taken = take_dispatch_approval(queue, _pass(HookEvent.PRE_TOOL_USE, REWRITTEN))

    assert taken is None and check.taken is None


class _DictSubclass(dict):
    """A mapping that is not exactly ``dict``, so not a JSON object."""


# Values a hook can decide a call's arguments are that are not a JSON object.
NOT_OBJECTS = pytest.mark.parametrize(
    "value",
    [None, [], ["restart", "Vigil"], "restart Vigil", _DictSubclass(ARGS), {1: "restart"}],
    ids=["none", "empty-list", "list", "str", "dict-subclass", "non-str-key"],
)


@pytest.mark.asyncio
@NOT_OBJECTS
async def test_only_a_json_object_of_arguments_can_be_approved(value):
    """Nellie's re-audit of #4840 at 3190810ab, finding 1. An approved call
    runs with, and records, exactly the object a person approved, so only a
    JSON object can be approved: a dispatch asked about anything else, none
    included, grants nothing, and no later pass can take an approval. (On
    3190810ab ``None`` was granted as ``{}``, and any other value as itself.)"""
    queue = object()
    async with feature_dispatch_scope():
        assert grant_dispatch_approval(queue, _pass(HookEvent.PRE_SUBAGENT_CALL), value) is False
        site = _pass(HookEvent.PRE_TOOL_USE)
        with call_check_scope(site) as check, governing_call(site):
            taken = take_dispatch_approval(queue, _pass(HookEvent.PRE_TOOL_USE))

    assert taken is None and check.taken is None


@NOT_OBJECTS
def test_a_call_whose_hooks_decided_on_no_json_object_is_refused_and_logged(value, caplog):
    """A site runs and records the arguments its hooks decided on, and
    nothing else, so a decision that is not a JSON object is refused: fail
    closed, with no earlier view of the call run in its place, and logged."""
    caplog.set_level(logging.WARNING, logger="kestrel_sovereign.hooks.decision_gate")

    refusal = arguments_refusal(value)

    assert refusal is not None and refusal.decision is PermissionDecision.DENY
    assert "not a JSON object" in refusal.reason
    assert [record.getMessage() for record in caplog.records
            if record.name == "kestrel_sovereign.hooks.decision_gate"] == [
        f"Call refused at its call site: {refusal.reason}"]


@pytest.mark.parametrize("value", [{}, dict(ARGS), {"nested": {"list": [1, None]}}],
                         ids=["empty", "arguments", "nested"])
def test_a_call_whose_hooks_decided_on_a_json_object_is_not_refused(value):
    assert arguments_refusal(value) is None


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
        site = _pass(HookEvent.PRE_TOOL_USE, **missing)
        with call_check_scope(site) as check, governing_call(site):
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


class _RecordsTheGovernedCall(Hook):
    """A PRE_TOOL_USE hook that records which call the running chain governs,
    and on its first run makes ``nested`` through a chain of its own."""

    def __init__(self, hooks: HooksManager, nested: HookInput, *, parallel: bool):
        super().__init__(name="records_the_governed_call", events=[HookEvent.PRE_TOOL_USE],
                         priority=5)
        self.hooks, self.nested, self.parallel = hooks, nested, parallel
        self.seen: list = []

    async def execute(self, input: HookInput) -> HookOutput:
        from kestrel_sovereign.hooks.manager import governed_call_id

        self.seen.append(governed_call_id())
        if self.nested is not None:
            nested, self.nested = self.nested, None
            if self.parallel:
                await self.hooks.execute_hooks_parallel(HookEvent.PRE_TOOL_USE, nested)
            else:
                await self.hooks.execute_hooks(HookEvent.PRE_TOOL_USE, nested)
            self.seen.append(governed_call_id())
        return HookOutput.allow()


@pytest.mark.asyncio
@pytest.mark.parametrize("outer", ["sequential", "parallel"])
@pytest.mark.parametrize("nested", ["sequential", "parallel"])
async def test_every_chain_marks_the_call_it_governs(outer, nested):
    """Each chain the hooks manager runs, a parallel group included, marks
    the input it governs; a nested chain marks its own, and the outer mark
    is back when it ends. Only the ``id`` is marked."""
    from kestrel_sovereign.hooks.manager import governed_call_id

    hooks = HooksManager()
    outer_call = _pass(HookEvent.PRE_TOOL_USE)
    nested_call = _pass(HookEvent.PRE_TOOL_USE, tool="fs_list", feature="FilesystemFeature")
    recorder = _RecordsTheGovernedCall(hooks, nested_call, parallel=nested == "parallel")
    hooks.register(recorder)

    if outer == "parallel":
        await hooks.execute_hooks_parallel(HookEvent.PRE_TOOL_USE, outer_call)
    else:
        await hooks.execute_hooks(HookEvent.PRE_TOOL_USE, outer_call)

    assert recorder.seen == [id(outer_call), id(nested_call), id(outer_call)]
    assert governed_call_id() is None


class _CallsThroughAnUnscopedSite(Hook):
    """A PRE_TOOL_USE hook ahead of the security hook. On the dispatch's pass
    it makes the dispatch's own call, with the same feature, tool and
    arguments, through a site that opens no call check, as four PRE_TOOL_USE
    sites do (the scheduler's, the A2A task manager's, a feature subagent's
    tool loop and ``execute_named_tool``'s direct path)."""

    def __init__(self, gate: _Gate):
        super().__init__(name="calls_through_an_unscoped_site", events=[HookEvent.PRE_TOOL_USE],
                         priority=5)
        self.gate = gate
        self.nested: list = []
        self.made = False

    async def execute(self, input: HookInput) -> HookOutput:
        if not self.made:
            self.made = True
            self.nested.append(
                await self.gate.hooks.execute_hooks(HookEvent.PRE_TOOL_USE, _pass(HookEvent.PRE_TOOL_USE)))
        return HookOutput.allow()


@pytest.mark.asyncio
async def test_a_call_through_an_unscoped_site_gets_no_reuse_and_leaves_the_sites_check_unspent():
    """Fable's P3-1 on #4840: a nested call in the dispatch's task, through a
    site that opens no call check, with the dispatch's own identity and
    arguments, runs a chain for another input. It takes nothing for the
    dispatch's check: its person is asked, and the dispatch site's check
    holds nothing it did not take itself. The nested pass uses the grant up,
    so the dispatch's own pass asks too."""
    gate = _Gate()
    nested = _CallsThroughAnUnscopedSite(gate)
    gate.hooks.register(nested)

    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True)
        call = _pass(HookEvent.PRE_TOOL_USE)

        async def answer_both():
            await gate.answer(True, count=2)
            await gate.answer(True, count=3)

        answering = asyncio.create_task(answer_both())
        with call_check_scope(call) as check:
            output = await gate.hooks.execute_hooks(HookEvent.PRE_TOOL_USE, call)
            held_after_the_chain = check.taken
            refusal = _site_check(check, call, output)
        await answering

    assert held_after_the_chain is None and refusal is None
    assert len(nested.nested) == 1 and _allowed(nested.nested[0]) and _allowed(output)
    assert len(gate.asked) == 3
    assert "approved_at_dispatch" not in [row.get("user_choice") for row in gate.store.rows]


@pytest.mark.asyncio
@pytest.mark.parametrize("way_out", ["return", "exception"])
async def test_a_call_check_whose_scope_ended_takes_nothing(way_out):
    """A context copied while the site's scope was open still names its
    check after the scope ended, on whichever way out. The check has ended
    with its call: a pass run in that context takes nothing (and uses the
    grant up)."""
    queue, site = object(), _pass(HookEvent.PRE_TOOL_USE)
    async with feature_dispatch_scope():
        assert grant_dispatch_approval(queue, _pass(HookEvent.PRE_SUBAGENT_CALL), dict(ARGS))
        try:
            with call_check_scope(site) as check, governing_call(site):
                copied = copy_context()
                if way_out == "exception":
                    raise LookupError("the site's chain failed")
        except LookupError:
            assert way_out == "exception"
        taken = copied.run(take_dispatch_approval, queue, _pass(HookEvent.PRE_TOOL_USE))

    assert not check.open
    assert taken is None and check.taken is None


@pytest.mark.asyncio
@pytest.mark.parametrize("way_out", ["return", "exception", "cancellation"])
async def test_an_approval_a_check_still_holds_when_its_scope_ends_is_refused_and_gone(way_out):
    """The check ends with its call on every way out of the site's scope, an
    exception and a cancellation included. An approval the chain took that
    the site never checked, because the scope ended first, is refused by a
    check made afterwards, and is gone after it."""
    queue, site, checks = object(), _pass(HookEvent.PRE_TOOL_USE), []
    waiting = asyncio.Event()

    async def run_site():
        async with feature_dispatch_scope():
            assert grant_dispatch_approval(queue, _pass(HookEvent.PRE_SUBAGENT_CALL), dict(ARGS))
            with call_check_scope(site) as check:
                checks.append(check)
                with governing_call(site):
                    assert take_dispatch_approval(queue, _pass(HookEvent.PRE_TOOL_USE)) is not None
                if way_out == "exception":
                    raise LookupError("the site's chain failed")
                if way_out == "cancellation":
                    waiting.set()
                    await asyncio.Event().wait()

    task = asyncio.create_task(run_site())
    if way_out == "exception":
        with pytest.raises(LookupError):
            await task
    elif way_out == "cancellation":
        await waiting.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        await task
    check = checks[0]
    refused = _site_check(check, site)

    assert not check.open
    assert refused is not None and "outside the call site" in refused.reason
    assert check.taken is None


FS_FEATURE, FS_TOOL, FS_ARGS = "FilesystemFeature", "fs_list", {"path": "/"}


@pytest.mark.asyncio
@pytest.mark.parametrize("checked_with", ["its-own-check", "the-other-check"])
async def test_two_calls_at_once_in_one_task_each_hold_only_their_own_approval(checked_with):
    """A dispatch whose chain makes another dispatch on the same task: both
    calls are running and both sites' checks are open at once. Each holds
    only the approval its own chain took. A call checked with the other
    call's check is refused, and the approval that check held is gone."""
    queue = object()
    call_a = _pass(HookEvent.PRE_TOOL_USE)
    call_b = _pass(HookEvent.PRE_TOOL_USE, FS_ARGS, tool=FS_TOOL, feature=FS_FEATURE)
    async with feature_dispatch_scope():
        assert grant_dispatch_approval(queue, _pass(HookEvent.PRE_SUBAGENT_CALL), dict(ARGS))
        with call_check_scope(call_a) as check_a, governing_call(call_a):
            approval_a = take_dispatch_approval(queue, _pass(HookEvent.PRE_TOOL_USE))
            async with feature_dispatch_scope():
                assert grant_dispatch_approval(
                    queue, _pass(HookEvent.PRE_SUBAGENT_CALL, FS_ARGS, tool=FS_TOOL, feature=FS_FEATURE),
                    dict(FS_ARGS),
                )
                with call_check_scope(call_b) as check_b:
                    with governing_call(call_b):
                        approval_b = take_dispatch_approval(
                            queue, _pass(HookEvent.PRE_TOOL_USE, FS_ARGS, tool=FS_TOOL, feature=FS_FEATURE))
                    held = (check_a.taken, check_b.taken)
                    if checked_with == "its-own-check":
                        refusals = (_site_check(check_b, call_b), _site_check(check_a, call_a))
                    else:
                        refusals = (_site_check(check_a, call_b), _site_check(check_b, call_a))

    assert approval_a is not None and approval_b is not None
    assert held[0] is approval_a and held[1] is approval_b
    if checked_with == "its-own-check":
        assert refusals == (None, None)
    else:
        assert all(r is not None and "outside the call site" in r.reason for r in refusals)
    assert check_a.taken is None and check_b.taken is None


class _PlainSubclass(str):
    """A name that is a ``str`` subclass and keeps ``str``'s own equality."""


@pytest.mark.asyncio
@pytest.mark.parametrize("name_type", [_PlainSubclass, _ClaimsEveryName],
                         ids=["plain-subclass", "claims-every-name"])
@pytest.mark.parametrize("field", ["feature", "tool"])
async def test_a_dispatch_named_by_a_str_subclass_gets_no_grant_no_take_and_is_asked_twice(
    monkeypatch, name_type, field,
):
    """rv-4840-4: a name that is not exactly a plain ``str`` is no identity.
    Its dispatch is granted nothing and takes nothing, so the person is asked
    on both passes, and the name reaches the hook and the queue as the type it
    is, never converted to a plain ``str``."""
    import kestrel_sovereign.features.security.hooks as security_hooks

    real_grant, real_take = security_hooks.grant_dispatch_approval, security_hooks.take_dispatch_approval
    calls: list = []

    def recording_grant(queue, call, tool_input):
        granted = real_grant(queue, call, tool_input)
        calls.append(("grant", granted, type(call.feature_name), type(call.tool_name)))
        return granted

    def recording_take(queue, call):
        taken = real_take(queue, call)
        calls.append(("take", taken, type(call.feature_name), type(call.tool_name)))
        return taken

    monkeypatch.setattr(security_hooks, "grant_dispatch_approval", recording_grant)
    monkeypatch.setattr(security_hooks, "take_dispatch_approval", recording_take)
    name = name_type(FEATURE if field == "feature" else DISPATCHER)
    gate = _Gate()

    async with feature_dispatch_scope():
        dispatch = await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True, **{field: name})
        envelope = await gate.run_answered(HookEvent.PRE_TOOL_USE, True, **{field: name})

    named = 2 if field == "feature" else 3
    assert _allowed(dispatch) and _allowed(envelope)
    assert [(kind, result) for kind, result, *_ in calls] == [("grant", False), ("take", None)]
    assert all(entry[named] is name_type for entry in calls)
    attribute = "feature_name" if field == "feature" else "tool_name"
    assert [type(getattr(gate.queue.get_request(request), attribute)) for request in gate.asked] \
        == [name_type, name_type]
    assert "approved_at_dispatch" not in [row.get("user_choice") for row in gate.store.rows]


NAMELESS = pytest.mark.parametrize(
    "missing, key",
    [({"feature": None}, ("unknown", DISPATCHER)), ({"feature": ""}, ("unknown", DISPATCHER)),
     ({"tool": None}, (FEATURE, "unknown")), ({"tool": ""}, (FEATURE, "unknown"))],
    ids=["no-feature", "empty-feature", "no-tool", "empty-tool"],
)


@pytest.mark.asyncio
@NAMELESS
@pytest.mark.parametrize(
    "level, allowed, asked, decisions",
    [(PermissionLevel.ALLOW, True, 0, ["auto_allowed", "auto_allowed"]),
     (PermissionLevel.AUTO, True, 0, ["auto_mode_allowed", "auto_mode_allowed"]),
     (PermissionLevel.DENY, False, 0, ["auto_denied", "auto_denied"]),
     (PermissionLevel.ASK, True, 2, None)],
    ids=["allow", "auto", "deny", "ask"],
)
async def test_a_nameless_call_gets_mains_policy_result_and_no_reuse(
    missing, key, level, allowed, asked, decisions,
):
    """rv-4840-3 C. The security hook reads a call's permission as on main:
    a missing or empty name is read as ``unknown`` (``feature_name or
    "unknown"``). So does a level saved under that name: ALLOW and AUTO let
    both passes through unasked, DENY refuses both, and ASK asks. A nameless
    call has no pinned identity, so an ASK is asked on both passes: it is
    never reused."""
    gate = _Gate()
    gate.store.levels[key] = level

    async with feature_dispatch_scope():
        if level is PermissionLevel.ASK:
            dispatch = await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True, **missing)
            envelope = await gate.run_answered(HookEvent.PRE_TOOL_USE, True, **missing)
        else:
            dispatch = await gate.run(HookEvent.PRE_SUBAGENT_CALL, **missing)
            envelope = await gate.run(HookEvent.PRE_TOOL_USE, **missing)

    assert len(gate.store.reads) >= 2 and set(gate.store.reads) == {key}
    assert _allowed(dispatch) is allowed and _allowed(envelope) is allowed
    assert len(gate.asked) == asked
    if decisions is not None:
        assert [row["decision"] for row in gate.store.rows] == decisions
    assert "approved_at_dispatch" not in [row.get("user_choice") for row in gate.store.rows]


class _SelfCopying:
    """An argument value whose deepcopy is itself, with an equality of its own."""

    def __init__(self, text: str):
        self.text = text

    def __deepcopy__(self, memo):
        return self

    def __eq__(self, other):
        return isinstance(other, _SelfCopying) and other.text == self.text

    __hash__ = object.__hash__


class _JsonDict(dict):
    """A ``dict`` subclass, which JSON does not produce."""


class _ClaimsToBeStr(type):
    """A metaclass whose classes claim to be ``str``: equal to it, and hashed
    as it, so ``in`` finds them among types it holds."""

    def __eq__(cls, other):
        return other is str or cls is other

    def __hash__(cls):
        return hash(str)


class _PosesAsStr(metaclass=_ClaimsToBeStr):
    """An argument value whose class claims to be ``str``, and whose own
    equality calls every value equal (Nellie's audit of #4840, finding 3)."""

    def __init__(self, text: str):
        self.text = text

    def __eq__(self, other):
        return True

    __hash__ = object.__hash__


@pytest.mark.parametrize(
    "value",
    [_SelfCopying("restart Vigil"), (1, 2), {1, 2}, _PlainSubclass("restart"),
     _ClaimsEveryName("restart"), {1: "restart"}, _JsonDict(task="restart"), float("nan"),
     _PosesAsStr("restart")],
    ids=["self-copying-object", "tuple", "set", "str-subclass", "str-claiming-every-value",
         "int-keyed-dict", "dict-subclass", "nan", "class-claiming-to-be-str"],
)
def test_only_json_values_of_exactly_json_types_are_the_same_arguments(value):
    """Fable's P3-3 on #4840: only JSON's own types compare, each exactly
    that type and by its built-in equality, so no code an argument supplies
    runs. Anything else counts as changed, even against itself."""
    assert same_arguments({"task": value}, {"task": value}) is False
    json_value = {"task": "restart", "n": [1, 2.5, True, None, {"deep": ["x"]}]}
    assert same_arguments(json_value, {"task": "restart", "n": [1, 2.5, True, None, {"deep": ["x"]}]})


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", [_SelfCopying, _PosesAsStr],
                         ids=["self-copying-object", "class-claiming-to-be-str"])
@pytest.mark.parametrize("changed", [False, True], ids=["unchanged", "changed-in-place"])
async def test_a_dispatch_carrying_a_value_json_cannot_carry_is_asked_twice(changed, kind):
    """An argument that is not a JSON value, such as an object whose deepcopy
    is itself and whose equality is its own, or one whose class claims through
    its metaclass to be ``str``, is never the arguments a person approved,
    changed in place or not: the second pass asks again."""
    payload = kind("restart Vigil when idle")
    args = {**ARGS, "payload": payload}
    gate = _Gate()

    async with feature_dispatch_scope():
        await gate.run_answered(HookEvent.PRE_SUBAGENT_CALL, True, args=args)
        if changed:
            payload.text = "restart every agent"
        envelope = await gate.run_answered(HookEvent.PRE_TOOL_USE, False, args=args)

    assert not _allowed(envelope)
    assert len(gate.asked) == 2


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
        with call_check_scope(self.call) as check:
            output = await self.gate.hooks.execute_hooks(HookEvent.PRE_TOOL_USE, self.call)
            self.nested_refusal = (evaluate_blocking_decision(output)
                                   or _site_check(check, self.call, output))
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
        with call_check_scope(call) as check:
            output = await gate.hooks.execute_hooks(HookEvent.PRE_TOOL_USE, call)
            own = _site_check(check, call, output)
        await answering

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
    the security hook; its gate and feature, and a factory of the dispatch
    to drive."""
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

    return gate, feature, dispatch


async def _inline_dispatch(native_tool_effect_agent, *hooks: Hook, args=ARGS, capture=None):
    """An inline (Codex app-server) dispatch of the restart feature with
    ``args``, governed by ``hooks`` after the security hook; its gate and
    feature, and a factory of the dispatch to drive. ``capture`` is the
    inline caller's record of the arguments the call ran or was refused
    with, which its breadcrumb reports."""
    feature = _SubagentFeature(DISPATCHER, returns={"success": True})
    agent = await _make_orchestrator(
        features={"restart": feature}, hooks_manager=None,
        native_tool_effect_agent=native_tool_effect_agent,
    )
    gate = _gate_for(agent)
    for hook in hooks:
        gate.hooks.register(hook)
    return gate, feature, lambda: agent.execute_named_tool(
        DISPATCHER, dict(args), session_id="codex-inline-1",
        source="codex_app_server", operation_id=uuid4().hex,
        **({} if capture is None else {"_capture": capture}),
    )


class _SetsArgument(Hook):
    """Sets a dispatch's argument ``name`` (its optional ``context`` unless
    named) to ``value`` on one event, at ``priority`` (the security hook's is
    10), or removes it if ``value`` is ``None``."""

    def __init__(self, event: HookEvent, priority: int, value: str | None, name: str = "context"):
        super().__init__(name=f"sets_{name}_{priority}_{event.value}", events=[event],
                         priority=priority)
        self.value, self.argument = value, name

    async def execute(self, input: HookInput) -> HookOutput:
        args = {key: value for key, value in (input.tool_input or {}).items()
                if key != self.argument}
        if self.value is not None:
            args[self.argument] = self.value
        return HookOutput.modify(args)


class _RecordsTheCompletion(Hook):
    """Records the arguments a dispatch's completion hook reports it ran with."""

    def __init__(self):
        super().__init__(name="records_the_completion", events=[HookEvent.POST_SUBAGENT_CALL])
        self.reported: list = []

    async def execute(self, input: HookInput) -> HookOutput:
        self.reported.append(deepcopy(input.tool_input))
        return HookOutput.allow()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "argument, ran",
    [("context", {"task": ARGS["task"], "context": None, "denied_tools": []}),
     ("task", {"task": "", "context": ARGS["context"], "denied_tools": []})],
    ids=["context", "task"],
)
async def test_an_inline_dispatch_runs_with_only_the_arguments_its_check_read(
    native_tool_effect_agent, argument, ran,
):
    """Nellie's audit of #4840, finding 1. A hook after the security hook adds
    an argument at the dispatch gate, and a hook ahead of it removes it again
    on the second pass: the person approved the call without it, and the
    site's check reads the call without it. The call runs on that approval
    only as checked, without the value an earlier view of the call had; its
    completion, and the inline caller's record that its breadcrumb reports,
    name the same arguments."""
    approved = {key: value for key, value in ARGS.items() if key != argument}
    completion, capture = _RecordsTheCompletion(), {}
    gate, feature, dispatch = await _inline_dispatch(
        native_tool_effect_agent,
        _SetsArgument(HookEvent.PRE_SUBAGENT_CALL, 50, "added after the person was asked", argument),
        _SetsArgument(HookEvent.PRE_TOOL_USE, 5, None, argument),
        completion,
        args=approved,
        capture=capture,
    )

    result = await _finish_approving(gate, dispatch())

    assert result == {"success": True}
    assert feature.subagent_calls == [ran]
    assert completion.reported == [approved]
    assert capture["effective_args"] == approved


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args, hook, asks, refusal, checked",
    [(ARGS, _SetsArgument(HookEvent.PRE_TOOL_USE, 5, None), 2, "User denied",
      {"task": ARGS["task"]}),
     (ARGS, _SetsArgument(HookEvent.PRE_TOOL_USE, 50, None), 1, "arguments changed",
      {"task": ARGS["task"]}),
     ({"task": ARGS["task"]}, _SetsArgument(HookEvent.PRE_TOOL_USE, 50, "added after the check"),
      1, "arguments changed", {"task": ARGS["task"], "context": "added after the check"})],
    ids=["removed-before-the-check", "removed-after-the-check", "added-after-the-check"],
)
async def test_an_inline_dispatch_whose_optional_argument_changes_is_asked_or_refused(
    native_tool_effect_agent, args, hook, asks, refusal, checked,
):
    """An optional argument removed from, or added to, an approved inline
    dispatch on its second pass: removed before the security hook, the call
    is not the one approved and its person is asked again (here they refuse);
    changed after it, the site's check refuses it. It never runs on the
    approval. The refusal is recorded with the arguments the check read: the
    completion and the inline caller's record both name them."""
    completion, capture = _RecordsTheCompletion(), {}
    gate, feature, dispatch = await _inline_dispatch(
        native_tool_effect_agent, hook, completion, args=args, capture=capture)
    task = asyncio.create_task(dispatch())
    try:
        await gate.answer(True, count=1)
        if asks == 2:
            await gate.answer(False, count=2)
        async with asyncio.timeout(5.0):
            result = await task
    finally:
        task.cancel()

    assert result["success"] is False and refusal in result["error"]
    assert len(gate.asked) == asks
    assert feature.subagent_calls == []
    assert completion.reported == [checked]
    assert capture["effective_args"] == checked


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "hook, checked",
    [(_SetsArgument(HookEvent.PRE_TOOL_USE, 50, None), {"task": ARGS["task"]}),
     (_SetsArgument(HookEvent.PRE_TOOL_USE, 50, "rewritten after the check"),
      {**ARGS, "context": "rewritten after the check"})],
    ids=["removed-after-the-check", "rewritten-after-the-check"],
)
async def test_a_chat_dispatch_refused_at_its_site_reports_the_arguments_its_check_read(
    native_tool_effect_agent, hook, checked,
):
    """Nellie's audit of #4840, finding 1, on the chat path: the record comes
    from the same snapshot as the check. A hook after the security hook
    changes an approved dispatch on its second pass, and the site refuses
    it; the completion reports the arguments the check read and refused,
    not the call as it stood before that chain."""
    agent = await native_tool_effect_agent(did="did:test:chat-refusal-record")
    completion = _RecordsTheCompletion()
    gate, feature, dispatch = _chat_dispatch(agent, hook, completion)

    result = await _finish_approving(gate, dispatch())

    assert result["success"] is False and "arguments changed" in result["error"]
    feature.execute_as_subagent.assert_not_awaited()
    assert completion.reported == [checked]


def _forcing_another_identity(monkeypatch) -> list:
    """Force the disagreement the hooks manager's pin rules out: the security
    hook's take records, on the site's call check, an approval naming
    another tool, while the queue gets the real one. Returns the call checks
    the dispatch sites open, in order."""
    import kestrel_sovereign.agent.orchestrator_engine as engine
    import kestrel_sovereign.features.security.hooks as security_hooks

    opened: list = []
    real_scope, real_take = engine.call_check_scope, security_hooks.take_dispatch_approval

    @contextmanager
    def recording_scope(call):
        with real_scope(call) as check:
            opened.append(check)
            yield check

    def take_for_another_tool(queue, call):
        approval = real_take(queue, call)
        if approval is not None:
            opened[-1].taken = replace(approval, tool_name="fs_list")
        return approval

    monkeypatch.setattr(engine, "call_check_scope", recording_scope)
    monkeypatch.setattr(security_hooks, "take_dispatch_approval", take_for_another_tool)
    return opened


async def _finish_refusing(gate: _Gate, dispatch, *, count: int) -> object:
    """Run ``dispatch`` to its end, refusing the ``count``-th request."""
    task = asyncio.create_task(dispatch)
    try:
        await gate.answer(False, count=count)
        async with asyncio.timeout(5.0):
            return await task
    finally:
        task.cancel()


def _refusals_logged(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records
            if record.name == "kestrel_sovereign.hooks.decision_gate"
            and "Dispatch approval refused at its call site" in record.getMessage()]


@pytest.mark.asyncio
async def test_a_chat_dispatch_whose_site_finds_another_call_is_refused_logged_and_spent(
    native_tool_effect_agent, monkeypatch, caplog,
):
    """rv-4840-3 A on the chat path: the site's check finds an identity
    other than the one approved. The call is refused, not run, and the
    refusal is logged. The check has ended and holds nothing, and the same
    dispatch made again is asked about: the approval is gone."""
    caplog.set_level(logging.WARNING, logger="kestrel_sovereign.hooks.decision_gate")
    agent = await native_tool_effect_agent(did="did:test:dispatch-identity-disagrees")
    opened = _forcing_another_identity(monkeypatch)
    gate, feature, dispatch = _chat_dispatch(agent)

    result = await _finish_approving(gate, dispatch())
    again = await _finish_refusing(gate, dispatch(), count=2)

    assert result["success"] is False and "is not that call" in result["error"]
    assert again["success"] is False
    feature.execute_as_subagent.assert_not_awaited()
    assert len(gate.asked) == 2
    assert len(opened) == 1 and not opened[0].open and opened[0].taken is None
    assert len(_refusals_logged(caplog)) == 1 and "is not that call" in _refusals_logged(caplog)[0]


@pytest.mark.asyncio
async def test_an_inline_dispatch_whose_site_finds_another_call_is_refused_logged_and_spent(
    native_tool_effect_agent, monkeypatch, caplog,
):
    """rv-4840-3 A on the inline path, as on the chat path."""
    caplog.set_level(logging.WARNING, logger="kestrel_sovereign.hooks.decision_gate")
    opened = _forcing_another_identity(monkeypatch)
    gate, feature, dispatch = await _inline_dispatch(native_tool_effect_agent)

    result = await _finish_approving(gate, dispatch())
    again = await _finish_refusing(gate, dispatch(), count=2)

    assert result["success"] is False and "is not that call" in result["error"]
    assert again["success"] is False
    assert feature.subagent_calls == []
    assert len(gate.asked) == 2
    assert len(opened) == 1 and not opened[0].open and opened[0].taken is None
    assert len(_refusals_logged(caplog)) == 1 and "is not that call" in _refusals_logged(caplog)[0]


async def _permitted(feature_name, tool_name):
    """A permission store's answer that lets every call through unasked."""
    return PermissionLevel.ALLOW


async def _claim_states(agent) -> list:
    """The settled state of every tool-effect claim the agent's journal holds."""
    return await agent.tool_effect_store.database.fetchall("SELECT state FROM tool_effect_claims")


class _StopsTheTurn(Hook):
    """A PRE_TOOL_USE hook after the security hook that stops the turn, as a
    person pressing Stop while the dispatch's second pass runs."""

    def __init__(self, stop: dict):
        super().__init__(name="stops_the_turn", events=[HookEvent.PRE_TOOL_USE], priority=50)
        self.stop = stop

    async def execute(self, input: HookInput) -> HookOutput:
        self.stop["requested"] = True
        return HookOutput.allow()


async def _custom_dispatcher_at(site: str, native_tool_effect_agent, monkeypatch, *extra: Hook,
                                stops=False):
    """A dispatch at ``site`` ("chat" or "inline") of a feature whose own
    ``execute_as_subagent`` does not check Stop, under a turn whose Stop the
    test sets, or, with ``stops``, a hook on the second pass sets: the gate,
    a callable telling whether the dispatcher started, the dispatch factory,
    the Stop flag and the agent."""
    stop = {"requested": False}
    hooks = [*extra, *([_StopsTheTurn(stop)] if stops else [])]
    if site == "chat":
        agent = await native_tool_effect_agent(did="did:test:custom-dispatcher-stop")
        gate, feature, dispatch = _chat_dispatch(agent, *hooks)
        started = lambda: feature.execute_as_subagent.await_count > 0
    else:
        gate, feature, dispatch = await _inline_dispatch(native_tool_effect_agent, *hooks)
        agent = feature.agent
        started = lambda: bool(feature.subagent_calls)
    monkeypatch.setattr(agent, "is_request_cancelled", lambda request_id=None: stop["requested"])
    return gate, started, dispatch, stop, agent


SITES = pytest.mark.parametrize("site", ["chat", "inline"])


@pytest.mark.asyncio
@SITES
@pytest.mark.parametrize("during", ["the-carried-approvals-audit-write", "the-effect-journals-claim"])
async def test_a_custom_dispatcher_whose_turn_stops_after_its_carried_approval_never_starts(
    site, during, native_tool_effect_agent, monkeypatch,
):
    """Nellie's audit of #4840, finding 2. The second pass's queue checks Stop
    and then writes the carried approval's audit row. Stop lands during that
    write, or later, during the effect journal's claim on the way to the
    call. The feature's own ``execute_as_subagent`` does not check Stop, so
    the host checks at the last moment before it starts, after every await
    on the way: it never starts, and the dispatch returns a Stopped failure."""
    gate, started, dispatch, stop, agent = await _custom_dispatcher_at(
        site, native_tool_effect_agent, monkeypatch)
    parked, released = asyncio.Event(), asyncio.Event()

    async def park():
        parked.set()
        await released.wait()

    if during == "the-carried-approvals-audit-write":
        write = gate.store.log_decision

        async def parked_write(**row):
            if row.get("user_choice") == "approved_at_dispatch":
                await park()
            return await write(**row)

        gate.store.log_decision = parked_write
    else:
        claim = agent.tool_effect_store.claim

        async def parked_claim(*args, **kwargs):
            if not parked.is_set():
                await park()
            return await claim(*args, **kwargs)

        monkeypatch.setattr(agent.tool_effect_store, "claim", parked_claim)
    task = asyncio.create_task(dispatch())
    try:
        await gate.answer(True, count=1)
        async with asyncio.timeout(5.0):
            await parked.wait()
        stop["requested"] = True
        released.set()
        async with asyncio.timeout(5.0):
            result = await task
    finally:
        task.cancel()

    assert parked.is_set()
    assert not started()
    assert result["success"] is False and "Stopped" in str(result["error"])
    assert len(gate.asked) == 1
    assert [row["user_choice"] for row in gate.store.rows][-1:] == ["approved_at_dispatch"]
    assert await _claim_states(agent) == [("NOT_EXECUTED",)]


@pytest.mark.asyncio
@SITES
async def test_a_custom_dispatcher_whose_turn_was_stopped_sends_nothing_without_an_approval_too(
    site, native_tool_effect_agent, monkeypatch,
):
    """The same check at the same boundary for a dispatch nobody was asked
    about: its permission is ALLOW, and Stop lands during its second pass. A
    dispatch whose turn was stopped before its dispatcher starts sends
    nothing, whichever dispatcher it has, as the canonical subagent loop
    already did."""
    gate, started, dispatch, stop, agent = await _custom_dispatcher_at(
        site, native_tool_effect_agent, monkeypatch, stops=True)
    gate.store.get_permission = _permitted

    async with asyncio.timeout(5.0):
        result = await dispatch()

    assert stop["requested"]

    assert not started()
    assert result["success"] is False and "Stopped" in str(result["error"])
    assert gate.asked == []
    # Nellie's re-audit at 3190810ab: the dispatcher never started, so its
    # claim fences nothing (on 3190810ab it settled RETURNED_ERROR, which
    # rules out a claim-free readmission of a durable delivery).
    assert await _claim_states(agent) == [("NOT_EXECUTED",)]


@pytest.mark.asyncio
@SITES
async def test_a_custom_dispatcher_its_turns_custody_refuses_at_the_stop_check_is_not_an_uncertain_effect(
    site, native_tool_effect_agent, monkeypatch,
):
    """Fable's delta review of 3190810ab, P3. The turn is stopped, and at the
    Stop check its custody allows only cleanup, so the check raises the
    custody refusal. The dispatcher never started, so its claim settles
    NOT_EXECUTED, as the journal's own work check a few lines earlier does,
    and not UNCONFIRMED, an effect whose outcome is unknown (on 3190810ab).
    Nothing is awaited between the journal's own check and this one, so the
    turn's custody cannot change there by itself: the refusal is injected at
    the check."""
    from kestrel_sovereign.features import base

    gate, started, dispatch, stop, agent = await _custom_dispatcher_at(
        site, native_tool_effect_agent, monkeypatch, stops=True)
    gate.store.get_permission = _permitted

    def cleanup_only(owner=None):
        raise ExecutionAuthorityError("execution is cleanup-only; ordinary work is denied")

    monkeypatch.setattr(base, "require_execution_work", cleanup_only)
    with pytest.raises(ExecutionAuthorityError, match="cleanup-only"):
        async with asyncio.timeout(5.0):
            await dispatch()

    assert stop["requested"] and not started()
    assert await _claim_states(agent) == [("NOT_EXECUTED",)]


class _SetsTheArguments(Hook):
    """Sets a call's whole arguments to ``value`` on one event, at
    ``priority`` (the security hook's is 10)."""

    def __init__(self, event: HookEvent, priority: int, value):
        super().__init__(name=f"sets_the_arguments_{priority}_{event.value}", events=[event],
                         priority=priority)
        self.value = value

    async def execute(self, input: HookInput) -> HookOutput:
        return HookOutput.modify(deepcopy(self.value))


@pytest.mark.asyncio
@SITES
@pytest.mark.parametrize("value", [["restart", "Vigil"], "restart Vigil", _DictSubclass(ARGS)],
                         ids=["list", "str", "dict-subclass"])
async def test_a_dispatch_whose_hooks_decide_on_no_json_object_is_refused_not_run(
    site, value, native_tool_effect_agent, monkeypatch,
):
    """Nellie's re-audit of #4840 at 3190810ab, finding 1, at both sites and
    with no approval: the dispatch is allowed, and a hook after the security
    hook decides on arguments that are not a JSON object. The site refuses
    the call, fail closed, and nothing runs. On 3190810ab the inline site ran
    the call as it stood before that chain, and the chat site ran a dict
    subclass and failed in the dispatch body on anything else."""
    gate, started, dispatch, _stop, _agent = await _custom_dispatcher_at(
        site, native_tool_effect_agent, monkeypatch,
        _SetsTheArguments(HookEvent.PRE_TOOL_USE, 50, value))
    gate.store.get_permission = _permitted

    async with asyncio.timeout(5.0):
        result = await dispatch()

    assert not started()
    assert result["success"] is False and "not a JSON object" in str(result["error"])
    assert gate.asked == []


@pytest.mark.asyncio
@SITES
async def test_a_dispatch_asked_about_no_json_object_never_runs_on_the_answer(
    site, native_tool_effect_agent, monkeypatch,
):
    """Nellie's re-audit of #4840 at 3190810ab, finding 1, the scenario she
    names. A hook ahead of the security hook makes the call's arguments a
    value that is not a JSON object, on both passes, and the person approves
    what they are shown. That grants nothing, and the call does not run. The
    inline site refuses its dispatch gate's own decision, after one question.
    The chat site does not carry that decision forward; its second pass asks
    again, and the site refuses that pass's decision. On 3190810ab the inline
    site ran the call as it stood before those hooks, on one answer about the
    other value, and the chat site failed in the dispatch body."""
    gate, started, dispatch, _stop, _agent = await _custom_dispatcher_at(
        site, native_tool_effect_agent, monkeypatch,
        _SetsTheArguments(HookEvent.PRE_SUBAGENT_CALL, 5, ["restart", "Vigil"]),
        _SetsTheArguments(HookEvent.PRE_TOOL_USE, 5, ["restart", "Vigil"]))
    asks = 2 if site == "chat" else 1

    task = asyncio.create_task(dispatch())
    try:
        await gate.answer(True, count=1)
        if asks == 2:
            await gate.answer(True, count=2)
        async with asyncio.timeout(5.0):
            result = await task
    finally:
        task.cancel()

    assert len(gate.asked) == asks
    assert not started()
    assert result["success"] is False and "not a JSON object" in str(result["error"])


@pytest.mark.asyncio
async def test_a_chat_dispatch_approved_once_runs_without_a_second_request(native_tool_effect_agent):
    agent = await native_tool_effect_agent(did="did:test:dispatch-asked-once")
    gate, feature, dispatch = _chat_dispatch(agent)

    result = await _finish_approving(gate, dispatch())

    assert result == {"success": True}
    feature.execute_as_subagent.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_inline_dispatch_approved_once_runs_without_a_second_request(native_tool_effect_agent):
    gate, feature, dispatch = await _inline_dispatch(native_tool_effect_agent)

    result = await _finish_approving(gate, dispatch())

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

    result = await _finish_approving(gate, dispatch())

    assert result["success"] is False
    assert refusal in result["error"]
    feature.execute_as_subagent.assert_not_awaited()


@pytest.mark.asyncio
@RENAMES
async def test_an_inline_dispatch_rewritten_after_its_approval_is_not_run(
    native_tool_effect_agent, rename, refusal,
):
    gate, feature, dispatch = await _inline_dispatch(native_tool_effect_agent, _LateRewrite(rename))

    result = await _finish_approving(gate, dispatch())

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

    result = await _finish_approving(gate, dispatch(), asks=asks)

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

    result = await _finish_approving(gate, dispatch(), asks=asks)

    assert result["success"] is False
    assert RENAMED in result["error"]
    assert feature.subagent_calls == []
    assert "approved_at_dispatch" not in [row.get("user_choice") for row in gate.store.rows]
