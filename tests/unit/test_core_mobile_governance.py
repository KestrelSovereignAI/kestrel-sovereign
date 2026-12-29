"""The constrained lane still uses Core's normal refusal order and prompt."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from kestrel_sdk.hooks.base import HookEvent
from pydantic import ValidationError

from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.security.mobile_core import CoreMobileRuntime, _Session, _require_supported_turn_hooks
from kestrel_sovereign.security.mobile_scope import MobileConversationOperation
from kestrel_sovereign.security.mobile_session_store import MobileSessionUnavailable
from kestrel_sovereign.security.shared_account_policy import BrowserAccountTier


@asynccontextmanager
async def span():
    yield


@pytest.mark.asyncio
async def test_local_governance_refusal_precedes_any_turn_effect(monkeypatch):
    monkeypatch.setattr("kestrel_sovereign.security.mobile_core.require_turn_start_allowed", AsyncMock())
    runtime = SimpleNamespace(lane=span(),
        check=AsyncMock(return_value=SimpleNamespace(tier=BrowserAccountTier.OWNER)),
        agent=SimpleNamespace(_turn_lifecycle=span, bootstrap_service=None,
            _get_privacy_transition_lock=lambda: SimpleNamespace(policy_span=span),
            features={"ResponseAuditFeature": SimpleNamespace(get_hooks=list)},
            hooks_manager=SimpleNamespace(get_enabled_hooks=lambda _: []),
            _maybe_audit=AsyncMock(), _genesis_audit_cognition_block=AsyncMock(return_value=None),
            require_cognition_admission=AsyncMock(side_effect=ExecutionAuthorityError("fixture refused")),
            _get_governing_constitution=AsyncMock(),
            llm_service=SimpleNamespace(generate_with_messages=AsyncMock())),
        build_owner_messages=AsyncMock(), canonical_write=AsyncMock())
    scope = SimpleNamespace(permission=SimpleNamespace(operation=MobileConversationOperation.CONTINUE))
    with pytest.raises(ExecutionAuthorityError):
        await CoreMobileRuntime.reply(runtime, scope, "Synthetic request")
    runtime.agent._maybe_audit.assert_awaited_once()
    runtime.agent._genesis_audit_cognition_block.assert_awaited_once()
    runtime.agent._get_governing_constitution.assert_not_awaited()
    runtime.build_owner_messages.assert_not_awaited()
    runtime.canonical_write.assert_not_awaited()
    runtime.agent.llm_service.generate_with_messages.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("degraded, budget", [(False, 8), (True, 8), (False, 0)])
async def test_prompt_plan_keeps_mandatory_context_without_unscoped_retrieval(degraded, budget):
    history = [{"role": "assistant", "content": "from the admitted session only"}]
    standard_system = "constitution; SOUL; AGENTS; State of Mind"
    manager = SimpleNamespace(
        build_context_plan=AsyncMock(return_value=SimpleNamespace(degraded_mode=degraded, salvage_requirement=None)),
        _render_context_plan=Mock(return_value=SimpleNamespace(system_prompt=standard_system,
            dynamic_user_context="", messages=history, budget_summary={"total_budget": budget})),
        counter=SimpleNamespace(count_messages=lambda _: 7))
    runtime = SimpleNamespace(agent=SimpleNamespace(context_manager=manager, storage=SimpleNamespace(
        privacy_mode=SimpleNamespace(value="NORMAL"))), load_context=AsyncMock(return_value=history))
    scope = SimpleNamespace(permission=SimpleNamespace(session_id=uuid4()))
    if degraded or budget == 0:
        with pytest.raises(ExecutionAuthorityError):
            await CoreMobileRuntime.build_owner_messages(runtime, scope, "constitution", "prompt")
    else:
        messages = await CoreMobileRuntime.build_owner_messages(runtime, scope, "constitution", "prompt")
        assert messages[0]["content"].startswith(standard_system)
        assert messages[1:] == [*history, {"role": "user", "content": "prompt"}]
    manager.build_context_plan.assert_awaited_once_with(query="prompt", constitution="constitution",
        include_briefing=False, include_memories=False, include_rag=False, include_episodes=False,
        privacy_mode="NORMAL", conversation_history=history, tools=[], session_id=str(scope.permission.session_id))


@pytest.mark.parametrize("event", [HookEvent.USER_PROMPT_SUBMIT, HookEvent.POST_RESPONSE, HookEvent.STOP])
def test_unsupported_turn_hooks_refuse_the_isolated_lane(event):
    agent = SimpleNamespace(features={"ResponseAuditFeature": SimpleNamespace(get_hooks=list)},
        hooks_manager=SimpleNamespace(get_enabled_hooks=lambda given: [object()] if given is event else []))
    with pytest.raises(MobileSessionUnavailable):
        _require_supported_turn_hooks(agent)


def test_continue_manifest_requires_read():
    with pytest.raises(ValidationError, match="requires|includes"):
        _Session(id=uuid4(), subject="synthetic", read=False, send=True)
