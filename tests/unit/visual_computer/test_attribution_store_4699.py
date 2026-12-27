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
from tests.unit.visual_computer.test_inference import (
    inference as inference,  # noqa: PLC0414 - explicit pytest fixture reexport
)
from tests.unit.visual_computer.test_step import step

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
async def test_no_store_refuses_a_step_by_name_before_it_observes(inference):
    x = inference
    x.service.set_observability_store(None)
    seen = _count_observations(x)

    with pytest.raises(ResourceUnsupported, match=ATTRIBUTION_STORE_UNAVAILABLE):
        with x.h.bind(x.ctx):
            await step(x, x.ctx, x.session.session_id)

    assert x.posts == [] and seen["observations"] == 0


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
    assert x.service.correlation_recorded("c") is True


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
    kept = service._UNRECORDED_CORRELATIONS_KEPT
    for n in range(kept + 1):
        service._note_unrecorded_correlation(f"c{n}")

    assert service.correlation_recorded("c0") is True  # the oldest was dropped
    assert service.correlation_recorded(f"c{kept}") is False
    assert service.correlation_recorded(f"c{kept}") is True  # asking forgets it
