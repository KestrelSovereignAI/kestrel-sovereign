"""A step whose plan failed before any proposal was bound ends ``failed`` (#4709).

Meridian's rulings rv-4709-1, rv-4709-1a and rv-4709-1b on #4709:

- Only the live original owner writes ``failed``, as a compare-and-swap
  against its claim bytes, and only for a failure the planner observed and
  classified by type. The step deadline, cancellation, execution-control and
  custody errors and anything unclassified leave the record planning.
- The first call re-raises the original error unchanged. The same ID then
  replays the failure and is never planned again; a new ID may proceed.
- The record carries a closed ``reason`` and ``image_sent`` (``none``,
  ``some`` or ``unknown``), from the plan's attempt rows.

The real router, OpenAI transport, lease route, planner, step and native
SQLite step writer run; only the model wire and, where a test says so, the
store are stand-ins.
"""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import httpx
import openai
import pytest
from kestrel_sdk.resources import ResourceOutcomeUnknown, ResourceUnsupported
from pydantic import BaseModel, ConfigDict, ValidationError
from typing import Literal

from kestrel_sdk.resources import ResourceConflict

from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.llm.openai_adapter import OpenAIAdapter
from kestrel_sovereign.llm.codex_app_server import CodexAppServerTransportError
from kestrel_sovereign.llm.image_transport import ATTRIBUTION_STORE_FAILING, LEASE_MODEL_EVIDENCE, NOT_SENT
from kestrel_sovereign.llm.output_ceiling import (
    INCOMPLETE_ATTEMPT_ATTR,
    IncompleteGenerationError,
    incomplete_generation,
)
from kestrel_sovereign.llm.retry import (
    ROUTES_SPENT_ATTR,
    AdvisedWaitExceedsRetryBudget,
    advised_wait_exceeding_budget,
    mark_routes_spent,
    routes_spent,
    state_aggregate_verdicts,
)
from kestrel_sovereign.llm.service import LLMServiceError, VisionAdmissionRefused
from kestrel_sovereign.llm.streaming import LLMStreamingError
from kestrel_sovereign.storage.current_visual_step import _CurrentVisualStepMutation
from kestrel_sovereign.visual_computer.inference import (
    VisualPlanError,
    VisualRecordRefused,
    VisualRecordRefusedAfterSend,
    require_record_writable,
)
from kestrel_sovereign.visual_computer.repository import CustodyIntegrityError
from kestrel_sovereign.visual_computer.step import (
    PlanFailure,
    PlanningRecord,
    StepIntent,
    _OriginalVisualStep,
    run_step,
)
from tests.unit.test_lease_stream_images_4583 import (
    _cold_model_cache as _cold_model_cache,  # noqa: PLC0414 - autouse fixture reexport
)
from tests.unit.visual_computer.test_attribution_store_4699 import _Store
from tests.unit.visual_computer.test_inference import (
    inference as inference,  # noqa: PLC0414 - explicit pytest fixture reexport
)
from tests.unit.visual_computer.test_inference_attribution import _failing_first_route, _rows, _store
from tests.unit.visual_computer.test_step import ATTRIBUTION
from tests.unit.visual_computer.test_vision_refusal import LEASE_REFUSAL, _activate_lease

FAILED = "visual inference failed or returned unsupported input"


async def _step(x, identifier="stable-step", *, planner=None, calls=None):
    """One step as the feature runs it, with the real planner by default."""

    async def plan(owner):
        if calls is not None:
            calls.append(owner)
        if planner is not None:
            return await planner(owner)
        return await x.planner.plan(x.ctx, x.session.session_id, "Click once", _step_owner=owner)

    with x.h.bind(x.ctx):
        return await run_step(
            x.h.runtime, x.ctx, x.session.session_id, identifier, "Click once",
            admit_plan=lambda: require_record_writable(x.planner.llm_service),
            planner=plan, configuration={"model": "scripted-unit-only"},
            configuration_current=lambda: None,
        )


async def _record(x, identifier="stable-step"):
    with x.h.bind(x.ctx):
        return await x.h.repository.action(x.h.runtime.scope(x.ctx), x.session.session_id, identifier)


async def _pending(x):
    with x.h.bind(x.ctx):
        return await x.h.repository.has_pending_actions(x.h.runtime.scope(x.ctx), x.session.session_id)


async def _replays(x, failure, identifier="stable-step"):
    """The same ID replays the failure, plans nothing and sends nothing."""
    calls, posts = [], len(x.posts)
    result = await _step(x, identifier, calls=calls)
    assert result == {
        "action_id": identifier, "state": "failed", "reason": failure.reason,
        "image_sent": failure.image_sent, "receipt": None,
        "attribution": None, "attribution_state": "not_retained",
    }
    assert calls == [] and len(x.posts) == posts and x.h.adapter.effects == 0


async def _a_new_id_completes(x, identifier="next-step"):
    result = await _step(x, identifier)
    assert result["receipt"]["outcome"] == "completed" and x.h.adapter.effects == 1


async def _stays_planning(x, identifier="stable-step"):
    """Both UNKNOWN errors apply, unchanged."""
    record = await _record(x, identifier)
    assert type(record) is PlanningRecord and record.state == "planning"
    assert await _pending(x)
    calls = []
    with pytest.raises(ResourceOutcomeUnknown, match="never replan"):
        await _step(x, identifier, calls=calls)
    with pytest.raises(ResourceOutcomeUnknown, match="Reconcile original session input"):
        await _step(x, "another-step", calls=calls)
    assert calls == [] and x.h.adapter.effects == 0


PIN = "openai:first"


def _spy_walk(x, monkeypatch):
    """What the route walk itself raised; ``plan`` hides it from its caller."""
    raised = []
    walk = x.service.generate_with_messages

    async def spied(**kwargs):
        try:
            return await walk(**kwargs)
        except BaseException as error:
            raised.append(error)
            raise

    monkeypatch.setattr(x.service, "generate_with_messages", spied)
    return raised


def _transports(store):
    return [row["metadata"]["image_transport"] for row in _rows(store)]


def _failing_routes(x):
    """Both routes receive the screenshot and fail; neither is a caller error."""
    async def server(request):
        if request.url.path.endswith("/chat/completions"):
            x.posts.append((request.url.host, json.loads(request.content)))
            return httpx.Response(401, json={"error": {"message": "route down", "type": "authentication_error",
                                                       "code": "invalid_api_key"}})
        return httpx.Response(404)
    clients = []
    for index, name in enumerate(("first", "second")):
        client = openai.AsyncOpenAI(api_key="synthetic", base_url=f"http://{name}.test/v1", max_retries=0,
                                    http_client=httpx.AsyncClient(transport=httpx.MockTransport(server)))
        x.service.providers[index]["client"] = client
        clients.append(client)
    return clients


# ------------------------------------------------------------ the record


def _intent():
    from kestrel_sdk.resources import ResourceScope

    return StepIntent(scope=ResourceScope(tenant_id="tenant", principal_id="principal"),
                      session_id="session", action_id="action", prompt="Click once",
                      configuration="{}", source_sha256="0" * 64)


def test_planning_and_finished_records_serialize_as_before():
    """Code that predates the failed state still opens every other record."""
    planning = PlanningRecord(intent=_intent(), session_sha256="1" * 64)
    finished = PlanningRecord(intent=_intent(), session_sha256="1" * 64, state="finished", answer="done")
    for record in (planning, finished):
        assert list(json.loads(record.model_dump_json())) == ["kind", "intent", "session_sha256", "state", "answer"]
        assert _old_open(record.model_dump_json()).state == record.state


@pytest.mark.parametrize("fields", [
    {"state": "failed", "image_sent": "none"},
    {"state": "failed", "reason": "provider_failed"},
    {"state": "failed", "reason": "provider_failed", "image_sent": "none", "answer": "x"},
    {"state": "failed", "reason": "provider_failed", "image_sent": "maybe"},
    {"state": "failed", "reason": "timed_out", "image_sent": "none"},
    {"state": "failed", "reason": "provider_failed", "image_sent": "none", "refused_check": LEASE_MODEL_EVIDENCE},
    {"state": "failed", "reason": "refused_before_dispatch", "image_sent": "none"},
    {"state": "failed", "reason": "refused_before_dispatch", "image_sent": "none", "refused_check": "made_up"},
    {"state": "failed", "reason": "proposal_rejected", "image_sent": "none"},
    {"state": "planning", "reason": "provider_failed"},
    {"state": "finished", "answer": "x", "image_sent": "some"},
    {"state": "planning", "answer": "x"},
], ids=lambda fields: ",".join(f"{k}={v}" for k, v in fields.items()))
def test_a_record_carries_a_failure_only_when_failed_and_only_closed_values(fields):
    with pytest.raises(ValidationError):
        PlanningRecord(intent=_intent(), session_sha256="1" * 64, **fields)


def test_a_plan_failure_holds_the_same_rules():
    assert PlanFailure("refused_before_dispatch", "none", LEASE_MODEL_EVIDENCE).refused_check == LEASE_MODEL_EVIDENCE
    for args in (("provider_failed", "maybe"), ("proposal_rejected", "unknown"),
                 ("refused_before_dispatch", "none"), ("record_store_refused", "none", LEASE_MODEL_EVIDENCE)):
        with pytest.raises(ValueError):
            PlanFailure(*args)


class _OldPlanningRecord(BaseModel):
    """``PlanningRecord`` as it was before #4709."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    kind: Literal["visual-step-v1"] = "visual-step-v1"
    intent: StepIntent
    session_sha256: str
    state: Literal["planning", "finished"] = "planning"
    answer: str | None = None


def _old_open(raw):
    return _OldPlanningRecord.model_validate_json(raw)


def test_code_before_the_failed_state_cannot_open_a_failed_row():
    """Downgrade is fail-closed: older code rejects the row (rv-4709-1 point 3),
    and its ``_open_action`` turns that into CustodyIntegrityError."""
    failed = PlanningRecord(intent=_intent(), session_sha256="1" * 64, state="failed",
                            reason="provider_failed", image_sent="some")
    with pytest.raises(ValidationError):
        _old_open(failed.model_dump_json())


# ---------------------------------------------- 1. strict vision refusal


@pytest.mark.asyncio
async def test_a_strict_vision_refusal_after_the_claim_ends_the_step_failed(inference, monkeypatch):
    x = inference
    await _activate_lease(x.service, monkeypatch)
    try:
        with pytest.raises(ResourceUnsupported) as refused:
            await _step(x)
        # The first call's error is unchanged (rv-3712-3).
        assert str(refused.value) == LEASE_REFUSAL and x.posts == []
        record = await _record(x)
        assert (record.state, record.reason, record.refused_check, record.image_sent) == (
            "failed", "refused_before_dispatch", LEASE_MODEL_EVIDENCE, "none")
        assert not await _pending(x)
        await _replays(x, PlanFailure("refused_before_dispatch", "none", LEASE_MODEL_EVIDENCE))
    finally:
        await x.service.deactivate_inference_lease(x.service._remote_lease.lease_id)
    await _a_new_id_completes(x)


@pytest.mark.asyncio
async def test_every_ordinary_route_refused_ends_the_step_provider_failed_with_nothing_sent(inference, monkeypatch):
    """On ordinary routes a strict refusal is recorded and the walk goes on, so
    ``plan`` sees the walk's aggregate: ``provider_failed`` with no refused
    check, and ``none`` because no route took the screenshot (rv-4709-1a)."""
    x = inference
    store = _store(x)
    raised = _spy_walk(x, monkeypatch)
    for route in x.service.providers:
        route["capabilities"]["supports_vision"] = False
    with pytest.raises(ResourceUnsupported) as failed:
        await _step(x)
    assert str(failed.value) == FAILED and x.posts == []
    assert routes_spent(raised[0]) and type(raised[0].__cause__) is VisionAdmissionRefused
    # Each refused route wrote its row, and the row says nothing was sent.
    assert _transports(store) == [NOT_SENT, NOT_SENT]
    record = await _record(x)
    assert (record.state, record.reason, record.refused_check, record.image_sent) == (
        "failed", "provider_failed", None, "none")
    await _replays(x, PlanFailure("provider_failed", "none"))


@pytest.mark.asyncio
async def test_a_refused_route_then_one_that_took_the_screenshot_ends_the_step_provider_failed_with_some_sent(
        inference):
    x = inference
    store = _store(x)
    x.service.providers[0]["capabilities"]["supports_vision"] = False
    clients = _failing_routes(x)
    try:
        with pytest.raises(ResourceUnsupported):
            await _step(x)
    finally:
        for client in clients:
            await client.close()
    assert [host for host, _ in x.posts] == ["second.test"]
    assert _transports(store)[0] == NOT_SENT and _transports(store)[1] != NOT_SENT
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "provider_failed", "some")


# ------------------------------------------------- 2. the #4699 race


@pytest.mark.asyncio
async def test_a_record_store_refusal_after_the_claim_ends_the_step_failed(inference, monkeypatch):
    """The race #4709 was filed for: another call's row fails between the
    step's own check and the plan's."""
    x = inference
    claim = _OriginalVisualStep.claim

    async def claim_then_another_row_fails(self, parent):
        await claim(self, parent)
        x.service._llm_call_ledger().failed(RuntimeError("another call's row"))

    monkeypatch.setattr(_OriginalVisualStep, "claim", claim_then_another_row_fails)
    with pytest.raises(VisualRecordRefused) as refused:
        await _step(x)
    assert refused.value.reason == ATTRIBUTION_STORE_FAILING and x.posts == []
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "record_store_refused", "none")
    await _replays(x, PlanFailure("record_store_refused", "none"))
    monkeypatch.setattr(_OriginalVisualStep, "claim", claim)
    x.service._llm_call_ledger().landed()
    await _a_new_id_completes(x)


@pytest.mark.asyncio
async def test_a_record_store_refusal_after_a_failed_row_says_the_image_may_have_left(inference):
    """The first route received the screenshot and its row failed: the record
    must not say ``none`` (rv-4699-1a)."""
    x = inference
    x.service.set_observability_store(_Store(failing=True))
    client = _failing_first_route(x)
    try:
        with pytest.raises(VisualRecordRefusedAfterSend):
            await _step(x)
    finally:
        await client.close()
    assert [host for host, _ in x.posts] == ["first.test"]
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "record_store_refused", "unknown")
    await _replays(x, PlanFailure("record_store_refused", "unknown"))


@pytest.mark.asyncio
async def test_a_record_store_refusal_after_a_refused_routes_row_failed_says_unknown(inference):
    """No route took the screenshot, but the refused route's own row failed to
    write, so the plan cannot say ``none`` (rv-4709-1a: a failed row is
    ``unknown``)."""
    x = inference
    x.service.set_observability_store(_Store(failing=True))
    x.service.providers[0]["capabilities"]["supports_vision"] = False
    with pytest.raises(VisualRecordRefused) as refused:
        await _step(x)
    assert type(refused.value) is VisualRecordRefused and x.posts == []
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "record_store_refused", "unknown")


# ---------------------------------------------- 3. every route failed


@pytest.mark.asyncio
async def test_every_route_failing_ends_the_step_provider_failed(inference):
    x = inference
    clients = _failing_routes(x)
    try:
        with pytest.raises(ResourceUnsupported) as failed:
            await _step(x)
    finally:
        for client in clients:
            await client.close()
    assert str(failed.value) == FAILED
    assert [host for host, _ in x.posts] == ["first.test", "second.test"]
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "provider_failed", "some")
    await _replays(x, PlanFailure("provider_failed", "some"))


@pytest.mark.asyncio
async def test_a_preferred_vendor_exhausted_ends_the_step_provider_failed(inference, monkeypatch):
    """The walk refuses to swap to an unconfigured vendor: its routes are spent."""
    x = inference
    raised = _spy_walk(x, monkeypatch)
    second = x.service.providers[1]
    second.update(name="gemini:second", vendor="gemini")
    client = _failing_first_route(x)
    try:
        with pytest.raises(ResourceUnsupported):
            await _step(x)
    finally:
        await client.close()
    assert str(raised[0]).startswith("Preferred route openai:first failed") and routes_spent(raised[0])
    assert [host for host, _ in x.posts] == ["first.test"]
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "provider_failed", "some")


class _HarnessDown(OpenAIAdapter):
    async def get_response(self, **kwargs):
        raise CodexAppServerTransportError("synthetic idle stall")


@pytest.mark.asyncio
async def test_a_harness_owned_failure_leaves_the_step_planning(inference, monkeypatch):
    """Raised at once, not as a spent walk: the harness owns it (rv-4709-1a)."""
    x = inference
    raised = _spy_walk(x, monkeypatch)
    x.service.providers[0]["adapter"] = _HarnessDown()
    with pytest.raises(ResourceUnsupported) as failed:
        await _step(x)
    assert type(failed.value) is ResourceUnsupported
    assert str(raised[0]).startswith("Harness-owned route openai:first failed")
    assert not routes_spent(raised[0])
    await _stays_planning(x)


@pytest.mark.asyncio
@pytest.mark.parametrize("routes", ["none-configured", "every-route-disabled", "local-only-with-no-local-route"])
async def test_a_walk_that_tried_no_route_leaves_the_step_planning(inference, monkeypatch, routes):
    """With no route to try, the walk still raises its stamped aggregate, but
    it spent nothing: a route-selection outcome (rv-4709-1b addendum)."""
    x = inference
    raised = _spy_walk(x, monkeypatch)
    local_only = False
    if routes == "none-configured":
        x.service.providers = []
    elif routes == "every-route-disabled":
        for route in x.service.providers:
            x.service._disabled_routes[route["name"]] = "synthetic permanent failure"
    else:
        for route in x.service.providers:
            route["is_local"] = False
        local_only = True

    async def plan(owner):
        return await x.planner.plan(x.ctx, x.session.session_id, "Click once", force_local_only=local_only,
                                    _step_owner=owner)

    with pytest.raises(ResourceUnsupported) as failed:
        await _step(x, planner=plan)
    assert type(failed.value) is ResourceUnsupported and x.posts == []
    assert str(raised[0]).startswith("All providers failed")
    assert INCOMPLETE_ATTEMPT_ATTR in vars(raised[0]) and not routes_spent(raised[0])
    await _stays_planning(x)


@pytest.mark.asyncio
async def test_every_routes_model_unavailable_ends_the_step_provider_failed_with_nothing_sent(
        inference, monkeypatch):
    """A route whose catalog lacks the model is refused inside the walk, like a
    strict vision refusal, so it counts as tried (rv-4709-1b addendum, read
    literally). Whether it should stay planning instead is on #4714."""
    x = inference
    raised = _spy_walk(x, monkeypatch)

    def model_unavailable(target_model, provider, **kwargs):
        raise x.service._catalog_rejection(provider, "gpt-4o")

    monkeypatch.setattr(x.service, "_resolve_concrete_model", model_unavailable)
    with pytest.raises(ResourceUnsupported):
        await _step(x)
    assert routes_spent(raised[0]) and x.posts == []
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "provider_failed", "none")


@pytest.mark.asyncio
async def test_a_pinned_route_disabled_earlier_leaves_the_step_planning(inference, monkeypatch):
    x = inference
    raised = _spy_walk(x, monkeypatch)
    x.service._disabled_routes[PIN] = "synthetic permanent failure"
    with pytest.raises(ResourceUnsupported) as failed:
        await _step(x, planner=_pinned(x))
    assert type(failed.value) is ResourceUnsupported and x.posts == []
    assert "was disabled earlier this session" in str(raised[0]) and not routes_spent(raised[0])
    await _stays_planning(x)


@pytest.mark.asyncio
async def test_the_plans_own_timeout_leaves_the_step_planning(inference, monkeypatch):
    """``plan`` bounds the model call itself. Its timeout is not classified."""
    x = inference
    policy = x.h.runtime.policy

    async def plan_with_a_short_bound(owner):
        # After the claim, so only ``plan``'s own bound is short.
        monkeypatch.setattr(x.h.runtime, "policy", replace(policy, operation_seconds=0.2))
        return await x.planner.plan(x.ctx, x.session.session_id, "Click once", _step_owner=owner)

    async def slow_answer():
        await asyncio.sleep(5)

    x.state.during_response = slow_answer
    with pytest.raises(ResourceUnsupported) as failed:
        await _step(x, planner=plan_with_a_short_bound)
    assert type(failed.value) is ResourceUnsupported
    x.state.during_response = None
    monkeypatch.setattr(x.h.runtime, "policy", policy)
    await _stays_planning(x)


def _pinned(x, before=None):
    """The real planner with the route pinned, as a configured visual model pins it."""
    async def plan(owner):
        if before is not None:
            before(owner)
        return await x.planner.plan(x.ctx, x.session.session_id, "Click once", model_override=PIN,
                                    _step_owner=owner)
    return plan


class _RouteRaises(OpenAIAdapter):
    def __init__(self, error):
        super().__init__()
        self.error = error

    async def get_response(self, **kwargs):
        raise self.error


@pytest.mark.asyncio
async def test_a_pinned_route_that_fails_ends_the_step_provider_failed(inference, monkeypatch):
    """A pinned route is spent when it fails; nothing falls back (rv-4709-1b)."""
    x = inference
    raised = _spy_walk(x, monkeypatch)
    client = _failing_first_route(x)
    try:
        with pytest.raises(ResourceUnsupported) as failed:
            await _step(x, planner=_pinned(x))
    finally:
        await client.close()
    assert str(failed.value) == FAILED
    assert str(raised[0]).startswith("Selected route openai:first failed") and routes_spent(raised[0])
    # Marked, not stamped: no verdict reader stops at it.
    assert not {INCOMPLETE_ATTEMPT_ATTR, "declined_wait"} & set(vars(raised[0]))
    assert [host for host, _ in x.posts] == ["first.test"] and x.h.adapter.effects == 0
    record = await _record(x)
    assert type(record) is PlanningRecord
    assert (record.state, record.reason, record.image_sent) == ("failed", "provider_failed", "some")
    await _replays(x, PlanFailure("provider_failed", "some"))


@pytest.mark.asyncio
async def test_a_pinned_route_refused_before_dispatch_ends_the_step_provider_failed_with_nothing_sent(
        inference, monkeypatch):
    """rv-4709-1b condition 6: an ordinary pinned route's refusal reaches the
    explicit raise, so no ``refused_check``."""
    x = inference
    store = _store(x)
    raised = _spy_walk(x, monkeypatch)
    x.service.providers[0]["capabilities"]["supports_vision"] = False
    with pytest.raises(ResourceUnsupported):
        await _step(x, planner=_pinned(x))
    assert str(raised[0]).startswith("Selected route openai:first failed") and routes_spent(raised[0])
    assert x.posts == [] and _transports(store) == [NOT_SENT]
    record = await _record(x)
    assert (record.state, record.reason, record.refused_check, record.image_sent) == (
        "failed", "provider_failed", None, "none")


@pytest.mark.asyncio
async def test_a_bare_model_pin_on_the_lease_route_ends_the_step_refused_before_dispatch(inference, monkeypatch):
    """rv-4709-1b condition 6, the case Meridian left open. A route-qualified
    pin never takes the lease route (#734), so it cannot reach the lease's
    refusal; a bare model pin with a lease active does, and the refusal
    reaches ``plan`` as itself, not through the explicit raise."""
    x = inference
    raised = _spy_walk(x, monkeypatch)
    await _activate_lease(x.service, monkeypatch)

    async def bare_pin(owner):
        return await x.planner.plan(x.ctx, x.session.session_id, "Click once", model_override="gpt-4o",
                                    _step_owner=owner)

    try:
        with pytest.raises(ResourceUnsupported) as refused:
            await _step(x, planner=bare_pin)
    finally:
        await x.service.deactivate_inference_lease(x.service._remote_lease.lease_id)
    assert str(refused.value) == LEASE_REFUSAL and type(raised[0]) is VisionAdmissionRefused
    record = await _record(x)
    assert (record.state, record.reason, record.refused_check, record.image_sent) == (
        "failed", "refused_before_dispatch", LEASE_MODEL_EVIDENCE, "none")


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", [
    AdvisedWaitExceedsRetryBudget(RuntimeError("429"), advised_seconds=6832, budget_seconds=840,
                                  retry_at=datetime(2026, 8, 26, 21, 0, tzinfo=UTC)),
    IncompleteGenerationError("the route stopped before its answer ended"),
], ids=["declined-wait", "incomplete"])
async def test_the_pinned_routes_verdicts_read_as_before(inference, monkeypatch, cause):
    """The marker changes no verdict: readers of the explicit raise still find
    its route's verdict through its cause, as an unmarked twin does."""
    x = inference
    raised = _spy_walk(x, monkeypatch)
    x.service.providers[0]["adapter"] = _RouteRaises(cause)
    with pytest.raises(ResourceUnsupported):
        await _step(x, planner=_pinned(x))
    err = raised[0]
    assert routes_spent(err) and not {INCOMPLETE_ATTEMPT_ATTR, "declined_wait"} & set(vars(err))
    twin = LLMServiceError(str(err))
    twin.__cause__ = err.__cause__
    assert incomplete_generation(err) is incomplete_generation(twin)
    assert advised_wait_exceeding_budget(err) is advised_wait_exceeding_budget(twin)
    assert cause in (incomplete_generation(err), advised_wait_exceeding_budget(err))


@pytest.mark.asyncio
async def test_a_pinned_routes_execution_control_error_leaves_the_step_planning(inference):
    x = inference
    x.service.providers[0]["adapter"] = _RouteRaises(ExecutionAuthorityError("synthetic authority loss"))
    with pytest.raises(ExecutionAuthorityError):
        await _step(x, planner=_pinned(x))
    await _stays_planning(x)


@pytest.mark.asyncio
async def test_the_step_deadline_on_a_pinned_route_leaves_the_step_planning(inference, monkeypatch):
    """The step's own deadline fires first: ``plan``'s bound is set later."""
    x = inference
    policy = x.h.runtime.policy
    monkeypatch.setattr(x.h.runtime, "policy", replace(policy, operation_seconds=0.5))
    deadline = _OriginalVisualStep.action_deadline

    def plan_bound_after_the_step(owner):
        monkeypatch.setattr(x.h.runtime, "policy", policy)
        monkeypatch.setattr(_OriginalVisualStep, "action_deadline",
                            lambda self: deadline(self) + timedelta(seconds=30))

    async def slow_answer():
        await asyncio.sleep(5)

    x.state.during_response = slow_answer
    with pytest.raises(TimeoutError):
        await _step(x, planner=_pinned(x, plan_bound_after_the_step))
    x.state.during_response = None
    monkeypatch.setattr(_OriginalVisualStep, "action_deadline", deadline)
    await _stays_planning(x)


@pytest.mark.asyncio
async def test_the_plans_own_timeout_on_a_pinned_route_leaves_the_step_planning(inference, monkeypatch):
    x = inference
    policy = x.h.runtime.policy

    def short_plan_bound(owner):
        monkeypatch.setattr(x.h.runtime, "policy", replace(policy, operation_seconds=0.2))

    async def slow_answer():
        await asyncio.sleep(5)

    x.state.during_response = slow_answer
    with pytest.raises(ResourceUnsupported) as failed:
        await _step(x, planner=_pinned(x, short_plan_bound))
    assert type(failed.value) is ResourceUnsupported
    x.state.during_response = None
    monkeypatch.setattr(x.h.runtime, "policy", policy)
    await _stays_planning(x)


@pytest.mark.asyncio
async def test_a_streaming_selected_route_error_carries_no_marker(inference):
    """The streaming walks stay unmarked (rv-4709-1b condition 7)."""
    x = inference
    client = _failing_first_route(x)
    try:
        with pytest.raises(LLMStreamingError, match="Selected route openai:first") as failed:
            async for _ in x.service.stream_with_messages(
                    messages=[{"role": "user", "content": "hello"}], model_override=PIN):
                pass
    finally:
        await client.close()
    assert ROUTES_SPENT_ATTR not in vars(failed.value) and not routes_spent(failed.value)


class _MarkedSubclass(LLMServiceError):
    pass


def _marked(error):
    return mark_routes_spent(error, [RuntimeError("route down")])


def _wrapped(wrapper):
    try:
        try:
            raise _marked(LLMServiceError("All providers failed"))
        except LLMServiceError as marked:
            raise wrapper from marked
    except Exception as error:
        return error


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    LLMServiceError("All providers failed"),
    _marked(_MarkedSubclass("All providers failed")),
    _wrapped(LLMServiceError("wrapped")),
    _wrapped(RuntimeError("wrapped")),
], ids=["unmarked", "marked-subclass", "wrapped-by-service-error", "wrapped-by-other"])
async def test_only_the_marked_error_itself_ends_the_step_provider_failed(inference, monkeypatch, error):
    x = inference

    async def walk_raises(**kwargs):
        raise error

    monkeypatch.setattr(x.service, "generate_with_messages", walk_raises)
    with pytest.raises(ResourceUnsupported) as failed:
        await _step(x)
    assert type(failed.value) is ResourceUnsupported
    await _stays_planning(x)


# ------------------------------------------------ 4. rejected proposals


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    {"action": {"kind": "key", "key": "Enter"}, "answer": ""},
    {"action": {"kind": "click", "x": 5, "y": 5}, "answer": ""},
], ids=["unavailable-action", "click-outside-the-screen"])
async def test_a_rejected_proposal_ends_the_step_failed(inference, answer):
    x = inference
    x.state.answer = answer
    with pytest.raises(ResourceUnsupported) as rejected:
        await _step(x)
    assert str(rejected.value) == FAILED and type(rejected.value) is VisualPlanError
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "proposal_rejected", "some")
    assert x.h.adapter.effects == 0
    await _replays(x, PlanFailure("proposal_rejected", "some"))
    x.state.answer = {"action": {"kind": "click", "x": 0, "y": 0}, "answer": ""}
    await _a_new_id_completes(x)


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [
    {"action": None, "answer": "x" * (64 * 1024)},
    {"proposal": "not the required object"},
], ids=["oversize-output", "not-a-visual-proposal"])
async def test_output_that_is_no_proposal_ends_the_step_failed(inference, answer):
    x = inference
    x.state.answer = answer
    with pytest.raises(ResourceUnsupported) as rejected:
        await _step(x)
    assert str(rejected.value) == FAILED and type(rejected.value) is VisualPlanError
    assert [host for host, _ in x.posts] == ["first.test"]
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "proposal_rejected", "some")
    await _replays(x, PlanFailure("proposal_rejected", "some"))


@pytest.mark.asyncio
async def test_a_screen_that_changed_while_the_model_planned_ends_the_step_failed(inference):
    x = inference
    original = x.h.adapter.observe

    async def changed(session):
        from hashlib import sha256

        from pydantic import SecretBytes

        value = await original(session)
        pixels = value.image.get_secret_value() + b"changed"
        return value.model_copy(update={"image": SecretBytes(pixels), "frame": value.frame.model_copy(
            update={"image_sha256": sha256(pixels).hexdigest()})})

    async def replace_screen():
        x.h.adapter.observe = changed

    x.state.during_response = replace_screen
    with pytest.raises(ResourceUnsupported) as conflict:
        await _step(x)
    assert str(conflict.value) == FAILED and x.h.adapter.effects == 0
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "screen_changed", "some")
    await _replays(x, PlanFailure("screen_changed", "some"))


@pytest.mark.asyncio
async def test_an_invalid_action_request_ends_the_step_failed(inference):
    x = inference

    async def invalid(owner):
        return {"action_request": {"action_id": "stable-step"}, "answer": "",
                "attribution": ATTRIBUTION, "attribution_state": "first_call"}

    with pytest.raises(ValidationError):
        await _step(x, planner=invalid)
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "proposal_rejected", "some")
    assert x.h.adapter.effects == 0
    await _replays(x, PlanFailure("proposal_rejected", "some"))


# ------------------------------------------------- 5. stays planning


@pytest.mark.asyncio
async def test_the_step_deadline_leaves_the_step_planning(inference, monkeypatch):
    x = inference
    policy = x.h.runtime.policy
    monkeypatch.setattr(x.h.runtime, "policy", replace(policy, operation_seconds=0.5))

    async def slow(owner):
        await asyncio.sleep(10)

    with pytest.raises(TimeoutError):
        await _step(x, planner=slow)
    monkeypatch.setattr(x.h.runtime, "policy", policy)
    await _stays_planning(x)


@pytest.mark.asyncio
async def test_cancellation_leaves_the_step_planning(inference):
    x = inference

    async def cancelled(owner):
        raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        await _step(x, planner=cancelled)
    await _stays_planning(x)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    RuntimeError("bounded unit failure"),
    ResourceUnsupported(FAILED),
    CustodyIntegrityError("custody"),
    ExecutionAuthorityError("authority"),
], ids=["unclassified", "unclassified-plan-error", "custody", "execution-control"])
async def test_an_unclassified_failure_leaves_the_step_planning(inference, error):
    x = inference

    async def failing(owner):
        raise error

    with pytest.raises(type(error)):
        await _step(x, planner=failing)
    await _stays_planning(x)


@pytest.mark.asyncio
async def test_a_provider_rejection_that_is_not_the_walks_aggregate_leaves_the_step_planning(inference):
    """A 400 is raised at once, not through ``state_aggregate_verdicts``."""
    x = inference
    x.state.error = "rejected"
    with pytest.raises(ResourceUnsupported) as failed:
        await _step(x)
    assert type(failed.value) is ResourceUnsupported
    x.state.error = None
    await _stays_planning(x)


@pytest.mark.asyncio
async def test_a_validation_error_from_inside_the_walk_leaves_the_step_planning(inference, monkeypatch):
    """Only the proposal parse in ``plan`` is ``proposal_rejected`` (rv-4709-1a)."""
    x = inference

    async def walk_raises(**kwargs):
        VisualProposalLike.model_validate({})

    class VisualProposalLike(BaseModel):
        required: str

    monkeypatch.setattr(x.service, "generate_with_messages", walk_raises)
    with pytest.raises(ResourceUnsupported) as failed:
        await _step(x)
    assert type(failed.value) is ResourceUnsupported
    await _stays_planning(x)


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    ResourceConflict("visual observation is no longer current"),
    RuntimeError("bounded unit observe failure"),
], ids=["conflict", "observe-failed"])
async def test_a_second_observation_that_fails_leaves_the_step_planning(inference, monkeypatch, error):
    """Only the frame comparison is ``screen_changed`` (rv-4709-1a)."""
    x = inference
    observe, calls = x.h.runtime.observe, []

    async def second_fails(*args, **kwargs):
        calls.append(True)
        if len(calls) == 2:
            raise error
        return await observe(*args, **kwargs)

    monkeypatch.setattr(x.h.runtime, "observe", second_fails)
    with pytest.raises(ResourceUnsupported) as failed:
        await _step(x)
    assert type(failed.value) is ResourceUnsupported and len(calls) == 2
    monkeypatch.setattr(x.h.runtime, "observe", observe)
    await _stays_planning(x)


# --------------------------------------- 6. the failed write itself fails


@pytest.mark.asyncio
async def test_a_failed_write_that_raises_leaves_the_step_planning(inference, monkeypatch, caplog):
    x = inference
    x.state.answer = {"action": {"kind": "key", "key": "Enter"}, "answer": ""}

    async def write_fails(self, parent, failure):
        raise RuntimeError("STEP-STORE-SENTINEL")

    fail = _OriginalVisualStep.fail
    monkeypatch.setattr(_OriginalVisualStep, "fail", write_fails)
    with pytest.raises(VisualPlanError):  # the plan's own error, unchanged
        await _step(x)
    monkeypatch.setattr(_OriginalVisualStep, "fail", fail)
    assert "STEP-STORE-SENTINEL" not in caplog.text
    assert any("Visual step failure (proposal_rejected) is unconfirmed (RuntimeError)" in record.getMessage()
               for record in caplog.records)
    await _stays_planning(x)


@pytest.mark.asyncio
async def test_an_ordinary_error_after_the_failed_write_committed_is_not_logged_as_unwritten(
        inference, monkeypatch, caplog):
    """The write committed, then the owner's check refused (its authority was
    withdrawn in that instant): the record is failed, and the log must not
    say it was not recorded (#4709 review P3)."""
    x = inference
    x.state.answer = {"action": {"kind": "key", "key": "Enter"}, "answer": ""}
    write = _OriginalVisualStep._write

    async def committed_then_retired(self, record, parent, *, mode, expected=b""):
        written = await write(self, record, parent, mode=mode, expected=expected)
        if mode == "fail":
            raise ResourceConflict("Original visual step retired")
        return written

    monkeypatch.setattr(_OriginalVisualStep, "_write", committed_then_retired)
    with pytest.raises(VisualPlanError):  # the plan's own error
        await _step(x)
    monkeypatch.setattr(_OriginalVisualStep, "_write", write)
    record = await _record(x)
    assert (record.state, record.reason) == ("failed", "proposal_rejected") and not await _pending(x)
    messages = [entry.getMessage() for entry in caplog.records if "Visual step failure" in entry.getMessage()]
    assert messages and not any("not recorded" in message or "stays" in message for message in messages)
    await _replays(x, PlanFailure("proposal_rejected", "some"))


@pytest.mark.asyncio
async def test_a_cancelled_failed_write_reaches_the_caller(inference, monkeypatch):
    """Cancellation during the write is never swallowed into the plan's error."""
    x = inference
    x.state.answer = {"action": {"kind": "key", "key": "Enter"}, "answer": ""}

    async def cancelled(self, parent, failure):
        raise asyncio.CancelledError

    fail = _OriginalVisualStep.fail
    monkeypatch.setattr(_OriginalVisualStep, "fail", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await _step(x)
    monkeypatch.setattr(_OriginalVisualStep, "fail", fail)
    await _stays_planning(x)


@pytest.mark.asyncio
async def test_a_failed_write_whose_ack_is_unknown_leaves_the_step_planning(inference, monkeypatch):
    x = inference
    x.state.answer = {"action": {"kind": "key", "key": "Enter"}, "answer": ""}
    commit = _CurrentVisualStepMutation.commit_step

    async def ack_unknown(self):
        if self._mode == "fail":
            raise ExecutionAuthorityError("Original current step native ACK absent")
        return await commit(self)

    monkeypatch.setattr(_CurrentVisualStepMutation, "commit_step", ack_unknown)
    # Execution-control evidence is never swallowed: it reaches the caller.
    with pytest.raises(ExecutionAuthorityError):
        await _step(x)
    monkeypatch.setattr(_CurrentVisualStepMutation, "commit_step", commit)
    await _stays_planning(x)


@pytest.mark.asyncio
async def test_no_write_but_the_fail_mode_records_a_failed_step(inference):
    """The one transition into ``failed`` is its own mode (rv-4709-1)."""
    x = inference

    async def write_failed_as_an_update(owner):
        # The planner runs inside the step's own binding.
        parent = await x.h.repository.get(x.h.runtime.scope(x.ctx), session_id=x.session.session_id)
        failed = PlanningRecord.model_validate({**owner._planning.model_dump(mode="python"), "state": "failed",
                                                "reason": "provider_failed", "image_sent": "some"})
        await owner._write(failed, parent, mode="update", expected=owner._claim)

    with pytest.raises(ExecutionAuthorityError, match="failure transition"):
        await _step(x, planner=write_failed_as_an_update)
    await _stays_planning(x)


# ------------------------------------------ 7. a pre-existing planning row


@pytest.mark.asyncio
async def test_a_planning_row_with_no_live_owner_stays_unknown(inference):
    """No sweeper: nobody saw how it ended, so it stays UNKNOWN, and a
    classified failure of another ID never reaches it."""
    x = inference

    async def lost(owner):
        raise RuntimeError("the owner went away")

    with pytest.raises(RuntimeError):
        await _step(x, planner=lost)
    await _stays_planning(x)
    x.state.answer = {"action": {"kind": "key", "key": "Enter"}, "answer": ""}
    with pytest.raises(ResourceOutcomeUnknown, match="Reconcile original session input"):
        await _step(x, "another-step")
    await _stays_planning(x)


# -------------------------------------------- 8. after bind_proposal


@pytest.mark.asyncio
async def test_a_failure_after_the_proposal_is_bound_writes_no_failed_state(inference, monkeypatch):
    x = inference

    async def act_fails(*args, **kwargs):
        raise VisualPlanError(FAILED, plan_failure=PlanFailure("provider_failed", "some"))

    monkeypatch.setattr(x.h.runtime, "act", act_fails)
    with pytest.raises(VisualPlanError):
        await _step(x)
    record = await _record(x)
    assert type(record) is PlanningRecord and record.state == "planning"


@pytest.mark.asyncio
async def test_an_owner_with_a_bound_proposal_cannot_write_failed(inference):
    x = inference
    seen = []

    async def bind_then_fail(owner):
        owner.bind_proposal(None)
        parent = await x.h.repository.get(x.h.runtime.scope(x.ctx), session_id=x.session.session_id)
        with pytest.raises(ExecutionAuthorityError, match="failed step differs"):
            await owner.fail(parent, PlanFailure("provider_failed", "some"))
        seen.append(True)
        raise RuntimeError("stop")

    with pytest.raises(RuntimeError):
        await _step(x, planner=bind_then_fail)
    assert seen


# ------------------------------------------------ the routes-spent marker


def test_a_marked_plain_service_error_is_spent_whatever_the_markers_value():
    marked = _marked(LLMServiceError("All providers failed"))
    assert routes_spent(marked)
    setattr(marked, ROUTES_SPENT_ATTR, None)
    assert routes_spent(marked)


def test_nothing_is_marked_for_a_walk_that_tried_no_route():
    error = mark_routes_spent(LLMServiceError("All providers failed"), [])
    assert ROUTES_SPENT_ATTR not in vars(error) and not routes_spent(error)


def test_the_verdict_stamp_is_not_the_marker():
    stamped = state_aggregate_verdicts(LLMServiceError("All providers failed"), [RuntimeError("route down")])
    assert INCOMPLETE_ATTEMPT_ATTR in vars(stamped) and not routes_spent(stamped)


@pytest.mark.parametrize("error", [
    LLMServiceError("Request rejected by openai:first: BadRequestError"),
    LLMServiceError("Harness-owned route openai:plan failed: CodexAppServerTransportError"),
    LLMServiceError("No LLM routes are configured"),
    _marked(VisionAdmissionRefused(LEASE_MODEL_EVIDENCE, ())),
    _marked(RuntimeError("not a service error")),
], ids=["provider-400", "harness-owned", "no-route", "marked-subclass", "marked-other-type"])
def test_nothing_else_is_spent(error):
    assert not routes_spent(error)
