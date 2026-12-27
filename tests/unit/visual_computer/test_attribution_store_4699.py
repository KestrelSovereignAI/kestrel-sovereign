"""No screenshot leaves unless its model-call row can be written (#4699 item 1).

Meridian's ruling rv-4699-1 on #4699:

- Q1: with no model-call store attached, ``visual_plan`` and
  ``visual_computer_step`` refuse by name before the screenshot leaves.
- Q2: when the store raises on an attributed call, that plan proceeds and keeps
  its attribution as ``not_recorded``; the next visual plan is refused before
  dispatch until any model-call row lands again. Non-visual calls are never
  refused. Health reports the latch and the failure count.

The real router and OpenAI image transport run against the scripted model
server of ``test_inference``; only the store is a stand-in, so it can fail.
"""

import json
import logging
from datetime import UTC, datetime
from types import SimpleNamespace


import pytest
from kestrel_sdk.computer_use import ActionRequest
from kestrel_sdk.resources import ResourceUnsupported

from kestrel_sovereign.execution_custody import ExecutionAuthorityError
from kestrel_sovereign.features.health.checks import check_llm_call_record
from kestrel_sovereign.llm.image_transport import (
    ATTRIBUTION_STORE_FAILING,
    ATTRIBUTION_STORE_UNAVAILABLE,
)
from kestrel_sovereign.llm.invocation_context import LLMInvocationContext
from kestrel_sovereign.a2a.stores.unified.observability_store import LoggedLLMCall
from kestrel_sovereign.llm.service import AttributionRecordRefused
from kestrel_sovereign.visual_computer.inference import VisualRecordRefused, VisualRecordRefusedAfterSend
from tests.unit.visual_computer.test_inference import (
    inference as inference,  # noqa: PLC0414 - explicit pytest fixture reexport
)
from tests.unit.visual_computer.test_host import AUTH, KEY, intent, path
from tests.unit.visual_computer.test_host import (
    visual_host as visual_host,  # noqa: PLC0414 - pytest fixture reexport
)
from tests.unit.visual_computer.test_inference_attribution import _failing_first_route
from tests.unit.visual_computer.test_step import step
from tests.unit.visual_computer.test_step_host import RecordingService

CLICK = {"action": {"kind": "click", "x": 0, "y": 0}, "answer": ""}
DONE = {"action": None, "answer": "Finished"}
STORE_ERROR = "STORE-ERROR-SENTINEL-4699"


class _Store:
    """A model-call store that raises while ``failing`` is set."""

    def __init__(self, *, failing=False):
        self.failing = failing
        self.rows = []

    async def log_llm_call(self, **row):
        if self.failing:
            raise RuntimeError(STORE_ERROR)
        self.rows.append(row)
        return LoggedLLMCall(event_id=f"row-{len(self.rows)}", metadata=dict(row.get("metadata") or {}))


def _count_observations(x):
    seen = {"observations": 0}
    original = x.h.adapter.observe

    async def observe(session):
        seen["observations"] += 1
        return await original(session)

    x.h.adapter.observe = observe
    return seen


async def _plan(x, prompt="Click the screenshot"):
    with x.h.bind(x.ctx):
        return await x.planner.plan(x.ctx, x.session.session_id, prompt)


async def _text_call(x):
    return await x.service.generate_with_messages(
        messages=[{"role": "user", "content": "hello"}], tools=[])


async def _health(x):
    return await check_llm_call_record(SimpleNamespace(llm_service=x.service))


# ------------------------------------------------------------------ Q1


@pytest.mark.asyncio
async def test_no_store_refuses_a_plan_by_name_before_it_observes(inference):
    x = inference
    x.service.set_observability_store(None)
    seen = _count_observations(x)

    with pytest.raises(ResourceUnsupported, match=ATTRIBUTION_STORE_UNAVAILABLE) as refused:
        await _plan(x)

    assert "set_observability_store" in str(refused.value)
    assert x.posts == [] and seen["observations"] == 0


@pytest.mark.asyncio
async def test_no_store_refuses_a_step_before_it_claims_so_the_session_recovers(inference):
    x = inference
    x.service.set_observability_store(None)
    seen = _count_observations(x)
    x.state.answer = DONE

    with pytest.raises(ResourceUnsupported, match=ATTRIBUTION_STORE_UNAVAILABLE):
        with x.h.bind(x.ctx):
            await step(x, x.ctx, x.session.session_id)
    assert x.posts == [] and seen["observations"] == 0

    # No planning record was claimed, so nothing waits on reconciliation: once
    # a store is attached, the same action ID and a new one both run.
    x.service.set_observability_store(_Store())
    with x.h.bind(x.ctx):
        same = await step(x, x.ctx, x.session.session_id)
        other = await step(x, x.ctx, x.session.session_id, identifier="next-step")
    assert same["attribution_state"] == other["attribution_state"] == "first_call"


@pytest.mark.asyncio
async def test_health_names_a_missing_store(inference):
    x = inference
    x.service.set_observability_store(None)

    check = await _health(x)

    assert check["status"] == "warn"
    assert check["details"]["visual_planning"] == f"refused: {ATTRIBUTION_STORE_UNAVAILABLE}"


# ------------------------------------------------------------------ Q2


@pytest.mark.asyncio
async def test_a_failed_row_keeps_the_attribution_as_not_recorded(inference, caplog):
    x = inference
    x.service.set_observability_store(_Store(failing=True))
    x.state.answer = CLICK
    caplog.set_level(logging.INFO, logger="kestrel_sovereign.llm.service")

    result = await _plan(x)

    attribution = result["attribution"]
    assert (attribution["provider"], attribution["model"]) == ("openai:first", "gpt-4o")
    assert result["attribution_state"] == "not_recorded"
    # The usage line is now the only evidence of the attempt, and it is there.
    usage = [r for r in caplog.records if r.getMessage().startswith("llm.usage: ")]
    assert len(usage) == 1 and attribution["correlation_id"] in usage[0].getMessage()
    # The failure is an ERROR joined to the plan; the store's text is withheld.
    (error,) = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert attribution["correlation_id"] in error.getMessage()
    assert "attempt_id=" in error.getMessage() and STORE_ERROR not in error.getMessage()
    # The action is not blocked: the proposal still acts.
    with x.h.bind(x.ctx):
        receipt = await x.h.runtime.act(
            x.ctx, ActionRequest.model_validate_json(json.dumps(result["action_request"])))
    assert x.h.adapter.effects == 1 and receipt.outcome


@pytest.mark.asyncio
async def test_a_step_whose_row_failed_reports_not_recorded(inference):
    x = inference
    x.service.set_observability_store(_Store(failing=True))
    x.state.answer = DONE

    with x.h.bind(x.ctx):
        result = await step(x, x.ctx, x.session.session_id)

    assert result["attribution"]["provider"] == "openai:first"
    assert result["attribution_state"] == "not_recorded"


@pytest.mark.asyncio
async def test_after_a_failed_row_the_next_plan_is_refused_until_a_row_lands(inference):
    x = inference
    store = _Store(failing=True)
    x.service.set_observability_store(store)
    x.state.answer = DONE
    await _plan(x)
    sent = len(x.posts)
    seen = _count_observations(x)

    with pytest.raises(ResourceUnsupported, match=ATTRIBUTION_STORE_FAILING):
        await _plan(x)
    assert len(x.posts) == sent and seen["observations"] == 0
    check = await _health(x)
    assert check["status"] == "warn" and check["details"]["failures"] == 1
    assert check["details"]["visual_planning"] == f"refused: {ATTRIBUTION_STORE_FAILING}"

    # A non-visual call is never refused; once its row lands, the latch clears.
    store.failing = False
    assert (await _text_call(x)).content
    assert len(store.rows) == 1

    result = await _plan(x)
    assert result["attribution_state"] == "first_call"
    check = await _health(x)
    # The count does not reset: the row lost earlier is still lost.
    assert check["status"] == "warn" and check["details"]["failures"] == 1
    assert check["details"]["visual_planning"] == "available"


@pytest.mark.asyncio
async def test_a_row_of_another_modality_clears_the_latch(inference):
    x = inference
    store = _Store(failing=True)
    x.service.set_observability_store(store)
    x.state.answer = DONE
    await _plan(x)
    store.failing = False

    await x.service._log_llm_call(
        provider="openai:first", model="gpt-4o", duration_ms=1, success=True,
        modality="decision", caller="unit",
        invocation_context=LLMInvocationContext())

    assert x.service.attribution_record_refusal() is None
    assert (await _plan(x))["attribution_state"] == "first_call"


@pytest.mark.asyncio
async def test_a_non_visual_call_with_a_raising_store_still_answers(inference):
    x = inference
    x.service.set_observability_store(_Store(failing=True))

    response = await _text_call(x)

    assert response.content and len(x.posts) == 1


@pytest.mark.asyncio
async def test_an_execution_control_error_from_the_store_is_not_a_store_failure(inference):
    x = inference

    class _Revoked:
        async def log_llm_call(self, **row):
            raise ExecutionAuthorityError("authority withdrawn")

    x.service.set_observability_store(_Revoked())
    with pytest.raises(ExecutionAuthorityError):
        await x.service._log_llm_call(
            provider="openai:first", model="gpt-4o", duration_ms=1, success=True,
            invocation_context=LLMInvocationContext(correlation_id="c"))

    assert x.service.llm_call_record_health.failures == 0
    assert x.service.correlation_record("c").attribution_state == "first_call"


@pytest.mark.asyncio
async def test_a_fresh_store_reports_pass(inference):
    x = inference
    x.service.set_observability_store(_Store())

    assert (await _health(x))["status"] == "pass"
    await _text_call(x)
    check = await _health(x)
    assert check["status"] == "pass" and check["details"]["last_success_at"]


def test_unrecorded_correlations_are_bounded_and_forgotten_once_asked(inference):
    service = inference.service
    kept = service._CORRELATION_RECORDS_KEPT
    for n in range(kept + 1):
        service._note_correlation(f"c{n}", state="not_recorded")

    assert service.correlation_record("c0").attribution_state == "first_call"  # the oldest was dropped
    assert service.correlation_record(f"c{kept}").attribution_state == "not_recorded"
    assert service.correlation_record(f"c{kept}").attribution_state == "first_call"  # asking forgets it


# ------------------------------------------------- per attempt (review fixes)


@pytest.mark.asyncio
async def test_a_fallback_route_never_receives_the_screenshot_once_a_row_failed(inference):
    """The first route receives the screenshot and fails; its row cannot be
    written. The second route would answer, but must not get the image, and
    the refusal names the route that did (rv-4699-1a)."""
    x = inference
    x.service.set_observability_store(_Store(failing=True))
    client = _failing_first_route(x)
    try:
        with pytest.raises(VisualRecordRefusedAfterSend) as refused:
            await _plan(x)
    finally:
        await client.close()

    assert [host for host, _ in x.posts] == ["first.test"]
    error = refused.value
    assert error.reason == ATTRIBUTION_STORE_FAILING and error.attribution_state == "not_recorded"
    assert error.attribution == {"provider": "openai:first", "model": "gpt-4o", "locality": "local",
                                 "image_transport": "unknown", "vision_admission": "unknown",
                                 "correlation_id": error.attribution["correlation_id"]}
    assert len(error.attribution["correlation_id"]) == 32
    message = str(error)
    assert ATTRIBUTION_STORE_FAILING in message and "openai:first" in message
    assert "Nothing was sent" not in message and error.attribution["correlation_id"] in message


@pytest.mark.asyncio
async def test_a_refusal_after_a_recorded_route_reports_its_row_as_written(inference):
    """The first route's row landed; another call's row then failed, so the
    second route is refused. The route that saw the screenshot is named, and
    its row exists."""
    x = inference
    store = _Store()
    x.service.set_observability_store(store)
    ledger = x.service._llm_call_ledger()
    landed = ledger.landed

    def landed_then_another_call_failed():
        landed()
        ledger.failed(RuntimeError("another call's row"))

    ledger.landed = landed_then_another_call_failed
    client = _failing_first_route(x)
    try:
        with pytest.raises(VisualRecordRefusedAfterSend) as refused:
            await _plan(x)
    finally:
        await client.close()

    assert [host for host, _ in x.posts] == ["first.test"]
    assert refused.value.attribution_state == "first_call"
    assert refused.value.attribution["provider"] == "openai:first"
    [row] = store.rows
    assert row["metadata"]["correlation_id"] == refused.value.attribution["correlation_id"]


@pytest.mark.asyncio
async def test_the_walk_names_the_route_that_received_the_request(inference):
    x = inference
    x.service.set_observability_store(_Store(failing=True))
    client = _failing_first_route(x)
    try:
        with pytest.raises(AttributionRecordRefused) as refused:
            await x.service.generate_with_messages(
                messages=[{"role": "user", "content": "hello"}], tools=[],
                invocation_context=LLMInvocationContext(require_record=True))
    finally:
        await client.close()

    assert refused.value.sent == {"provider": "openai:first", "model": "gpt-4o", "locality": "local"}
    assert "nothing was sent" not in str(refused.value)


def test_the_http_surface_carries_the_route_that_received_the_screenshot():
    from kestrel_sovereign.visual_computer.http import _error

    attribution = {"provider": "openai:first", "model": "gpt-4o", "locality": "local",
                   "image_transport": "unknown", "vision_admission": "unknown", "correlation_id": "c" * 32}
    error = VisualRecordRefusedAfterSend(ATTRIBUTION_STORE_FAILING, attribution=attribution,
                                         attribution_state="not_recorded", image_sent="unknown")
    response = _error(error, False)
    assert response.status_code == 422
    assert json.loads(response.body) == {"error": {
        "code": "visual_unsupported", "reason": ATTRIBUTION_STORE_FAILING,
        "attribution": attribution, "attribution_state": "not_recorded"}}
    # Once input may have been prepared, the outcome is unknown, as for any error.
    assert json.loads(_error(error, True).body) == {"error": {"code": "visual_outcome_unknown"}}
    named = _error(VisualRecordRefused(ATTRIBUTION_STORE_UNAVAILABLE), False)
    assert json.loads(named.body) == {"error": {"code": "visual_unsupported",
                                                "reason": ATTRIBUTION_STORE_UNAVAILABLE}}
    bare = _error(ResourceUnsupported("refused"), False)
    assert json.loads(bare.body) == {"error": {"code": "visual_unsupported"}}


@pytest.mark.asyncio
async def test_a_plan_over_http_is_refused_by_name(visual_host):
    """The HTTP plan route names the record refusal beside its code."""
    client, agents, _ = visual_host
    service = agents["kite"].llm_service = RecordingService()
    admitted = await client.post(path() + "/requests", headers=AUTH, json=intent())
    sid = admitted.json()["session_id"]
    for reason in (ATTRIBUTION_STORE_UNAVAILABLE, ATTRIBUTION_STORE_FAILING):
        service.refusal = reason
        response = await client.post(path() + f"/sessions/{sid}/plan", headers=AUTH,
                                     json={"prompt": "Read the screen"})
        assert response.status_code == 422, response.text
        assert response.json() == {"error": {"code": "visual_unsupported", "reason": reason}}


@pytest.mark.asyncio
async def test_another_calls_row_landing_mid_walk_does_not_reopen_it(inference):
    """The latch is shared: another call's row may land between this plan's
    failed row and its next attempt. The plan's own failed row still keeps
    the screenshot from the second route."""
    x = inference
    x.service.set_observability_store(_Store(failing=True))
    ledger = x.service._llm_call_ledger()
    failed = ledger.failed

    def failed_then_another_call_landed(error):
        summary = failed(error)
        ledger.landed()
        return summary

    ledger.failed = failed_then_another_call_landed
    client = _failing_first_route(x)
    try:
        with pytest.raises(VisualRecordRefusedAfterSend) as refused:
            await _plan(x)
    finally:
        await client.close()

    assert [host for host, _ in x.posts] == ["first.test"]
    assert refused.value.attribution["provider"] == "openai:first"
    assert refused.value.attribution_state == "not_recorded"
    assert x.service.attribution_record_refusal() is None


@pytest.mark.asyncio
async def test_the_feature_step_refuses_before_it_claims(visual_host, monkeypatch):
    """The tool surface wires the admission into ``run_step``: a refused step
    claims no planning record, so the same ID plans once the store is back."""
    from kestrel_sovereign.auth import CallerContext, caller_context_scope
    from kestrel_sovereign.visual_computer.inference import VisualInference

    client, agents, _ = visual_host
    response = await client.post(path() + "/requests", headers=AUTH, json=intent())
    sid = response.json()["session_id"]
    feature = agents["kite"].features["VisualComputerFeature"]
    service = agents["kite"].llm_service = RecordingService()
    service.refusal = ATTRIBUTION_STORE_UNAVAILABLE
    planned = []

    async def plan(self, context, session_id, prompt, **kwargs):
        planned.append(kwargs["_step_owner"].proposal_action_id())
        return {"action_request": None, "answer": "Finished",
                "attribution": {"provider": "synthetic", "model": "synthetic",
                                "locality": "unknown", "correlation_id": "synthetic"},
                "attribution_state": "first_call"}

    monkeypatch.setattr(VisualInference, "plan", plan)
    with caller_context_scope(CallerContext.sovereign(credential=KEY)):
        with pytest.raises(ResourceUnsupported, match=ATTRIBUTION_STORE_UNAVAILABLE):
            await feature.visual_computer_step(sid, "tool-step", "Click once")
        assert planned == []
        # Had the refusal claimed a planning record, this would be refused as
        # needing reconciliation and never replanned.
        service.refusal = None
        answer = await feature.visual_computer_step(sid, "tool-step", "Click once")
    assert planned == ["tool-step"] and answer["state"] == "finished"
@pytest.mark.asyncio
async def test_a_call_that_does_not_require_its_row_is_not_marked_attributed(inference, caplog):
    """Every HTTP request carries a correlation ID; that alone does not make a
    chat call's failed row an attributed one."""
    x = inference
    x.service.set_observability_store(_Store(failing=True))
    caplog.set_level(logging.INFO, logger="kestrel_sovereign.llm.service")

    await x.service.generate_with_messages(
        messages=[{"role": "user", "content": "hello"}], tools=[],
        invocation_context=LLMInvocationContext(correlation_id="http-request"))

    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert [r for r in caplog.records if "Observability store failed for LLM call" in r.getMessage()]
    assert x.service.correlation_record("http-request").attribution_state == "first_call"


@pytest.mark.asyncio
async def test_a_text_call_that_requires_its_row_is_refused_on_any_route(inference):
    x = inference
    x.service.set_observability_store(None)

    with pytest.raises(AttributionRecordRefused) as refused:
        await x.service.generate_with_messages(
            messages=[{"role": "user", "content": "hello"}], tools=[],
            invocation_context=LLMInvocationContext(require_record=True))

    assert refused.value.reason == ATTRIBUTION_STORE_UNAVAILABLE and x.posts == []
    assert refused.value.sent is None and str(refused.value).endswith("nothing was sent")


def test_the_latch_follows_the_last_outcome_not_the_clock(monkeypatch):
    from kestrel_sovereign.a2a.stores.unified import observability_store

    times = iter([datetime(2026, 12, 26, 12, tzinfo=UTC), datetime(2026, 12, 26, 11, tzinfo=UTC),
                  datetime(2026, 12, 26, 10, tzinfo=UTC)])

    class _Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(times)

    monkeypatch.setattr(observability_store, "datetime", _Clock)
    ledger = observability_store.StoreWriteLedger()
    ledger.failed(RuntimeError("down"))
    ledger.landed()  # the clock stepped back an hour
    assert ledger.health.failing is False
    ledger.failed(RuntimeError("down again"))  # and back again
    assert ledger.health.failing is True and ledger.health.failures == 2


def test_a_managed_remote_route_raises_the_record_refusal_as_itself():
    """The managed remote route hides every other failure behind its generic
    message; this refusal says nothing about the lease, so it stays itself."""
    from tests.unit.test_private_inference_routing import _Host

    host = _Host()
    before = host._last_remote_error
    refusal = AttributionRecordRefused(ATTRIBUTION_STORE_FAILING)
    with pytest.raises(AttributionRecordRefused) as caught:
        host._raise_managed_remote_failure(refusal)
    assert caught.value is refusal and host._last_remote_error == before


@pytest.mark.asyncio
async def test_an_attempt_refused_with_nothing_sent_is_named(inference, monkeypatch):
    """The latch is set after the plan's own check and before its first
    attempt: the attempt's check refuses it by name, and nothing was sent."""
    x = inference
    x.service.set_observability_store(_Store())
    answers = iter([None])
    monkeypatch.setattr(x.service, "attribution_record_refusal",
                        lambda: next(answers, ATTRIBUTION_STORE_FAILING))

    with pytest.raises(VisualRecordRefused) as refused:
        await _plan(x)

    assert type(refused.value) is VisualRecordRefused
    assert refused.value.reason == ATTRIBUTION_STORE_FAILING
    assert str(refused.value).endswith("Nothing was sent") and x.posts == []
