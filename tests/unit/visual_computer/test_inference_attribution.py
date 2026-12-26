"""Which route saw a visual observation (#3712, rulings rv-3712-1 and rv-3712-1a).

The real router and OpenAI image transport run against a scripted model
server. These prove the attribution and telemetry contract, not that a live
model sees pixels.
"""
import asyncio
import base64
import json
import logging
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import openai
import pytest
from kestrel_sdk.computer_use import ScreenFrame, ScreenObservation

from kestrel_sovereign.execution_custody import (
    ExecutionAuthorityError,
    bind_native_execution_admission,
)
from kestrel_sovereign.llm.adapter import LLMResponse
from kestrel_sovereign.llm.invocation_context import (
    LLMInvocationContext,
    resolve_invocation_context,
)
from kestrel_sovereign.llm.service import REMOTE_ROUTE_NAME, LLMService
from kestrel_sovereign.visual_computer.inference import VisualInference
from tests.unit.visual_computer.test_inference import PNG
from tests.unit.visual_computer.test_inference import (
    inference as inference,  # noqa: PLC0414 - explicit pytest fixture reexport
)
from tests.unit.visual_computer.test_step import step

PROMPT_SENTINEL = "PROMPT-SENTINEL-3712"
ANSWER_SENTINEL = "ANSWER-SENTINEL-3712"
ERROR_SENTINEL = "ERROR-SENTINEL-3712"
# A distinct valid PNG: the 1x1 fixture image plus trailing bytes the decoder
# ignores, so its bytes and digest are unique to this module.
IMAGE_SENTINEL = PNG + b"IMAGE-SENTINEL-3712"


def _sentinel_screen(x):
    async def screenshot(session):
        return ScreenObservation(frame=ScreenFrame(observation_id=uuid4().hex, session_id=session.session_id,
            control_epoch=session.control_epoch, observed_at=datetime.now(UTC), width=1, height=1,
            image_sha256=sha256(IMAGE_SENTINEL).hexdigest(), media_type="image/png"), image=IMAGE_SENTINEL)
    x.h.adapter.observe = screenshot


def _store(x):
    store = AsyncMock()
    x.service.set_observability_store(store)
    return store


def _rows(store):
    return [call.kwargs for call in store.log_llm_call.await_args_list]


def _lines(caplog, prefix):
    return [json.loads(record.getMessage().split(prefix, 1)[1])
            for record in caplog.records if record.getMessage().startswith(prefix)]


def _usage_lines(caplog):
    return _lines(caplog, "llm.usage: ")


def _dispatch_lines(caplog):
    return _lines(caplog, "llm.dispatch: ")


DISPATCH_FIELDS = {"attempt_id", "provider", "model", "path", "locality", "correlation_id", "record_labels"}


def _failing_first_route(x):
    """The first route receives the screenshot and fails with private-looking text."""
    async def server(request):
        if request.url.path.endswith("/chat/completions"):
            x.posts.append((request.url.host, json.loads(request.content)))
            # A route failure (not a caller error), so the router falls back; 401 is not retried.
            return httpx.Response(401, json={"error": {"message": ERROR_SENTINEL, "type": "authentication_error",
                                                       "code": "invalid_api_key"}})
        return httpx.Response(404)
    client = openai.AsyncOpenAI(api_key="synthetic", base_url="http://first.test/v1", max_retries=0,
                                http_client=httpx.AsyncClient(transport=httpx.MockTransport(server)))
    x.service.providers[0]["client"] = client
    return client


def _contains_private(value):
    text = json.dumps(value, default=str)
    return [marker for marker in (PROMPT_SENTINEL, ANSWER_SENTINEL, ERROR_SENTINEL, "IMAGE-SENTINEL-3712",
                                  base64.b64encode(IMAGE_SENTINEL).decode(), sha256(IMAGE_SENTINEL).hexdigest())
            if marker in text]


@pytest.mark.asyncio
async def test_plan_reports_the_route_that_answered_and_labels_its_row(inference, caplog):
    x = inference
    store = _store(x)
    caplog.set_level(logging.INFO, logger="kestrel_sovereign.llm.service")
    with x.h.bind(x.ctx):
        result = await x.planner.plan(x.ctx, x.session.session_id, "inspect")
    attribution = result["attribution"]
    assert {key: attribution[key] for key in ("provider", "model", "locality")} == {
        "provider": "openai:first", "model": "gpt-4o", "locality": "local"}
    (row,) = _rows(store)
    assert row["provider"] == "openai:first" and row["success"] is True
    assert row["metadata"]["correlation_id"] == attribution["correlation_id"]
    assert row["metadata"]["locality"] == "local"
    # visual_plan proposes; it owns no action ID.
    assert row["metadata"]["record_labels"] == {"visual_session_id": x.session.session_id}
    (line,) = _usage_lines(caplog)
    assert line["correlation_id"] == attribution["correlation_id"]
    assert line["locality"] == "local" and line["record_labels"] == {"visual_session_id": x.session.session_id}


@pytest.mark.asyncio
async def test_every_route_that_received_the_screenshot_is_attributed(inference, caplog):
    # rv-3712-1 condition 3: a fallback means more than one route saw the
    # image. The failed one leaves its own row, with its own locality.
    x = inference
    store = _store(x)
    caplog.set_level(logging.INFO, logger="kestrel_sovereign.llm.service")
    client = _failing_first_route(x)
    x.service.providers[0]["is_local"] = False
    try:
        with x.h.bind(x.ctx):
            result = await x.planner.plan(x.ctx, x.session.session_id, "inspect")
    finally:
        await client.close()
    assert [host for host, _ in x.posts] == ["first.test", "second.test"]
    attribution = result["attribution"]
    assert (attribution["provider"], attribution["locality"]) == ("openai:second", "local")
    failed, answered = _rows(store)
    assert (failed["provider"], failed["success"], failed["metadata"]["locality"]) == ("openai:first", False, "remote")
    assert (answered["provider"], answered["success"], answered["metadata"]["locality"]) == ("openai:second", True, "local")
    for row in (failed, answered):
        assert row["metadata"]["correlation_id"] == attribution["correlation_id"]
        assert row["metadata"]["record_labels"]["visual_session_id"] == x.session.session_id
    assert [line["locality"] for line in _usage_lines(caplog)] == ["remote", "local"]
    # rv-3712-1b: one dispatch line per attempt, each joined by attempt_id to
    # the row and usage line its attempt left.
    dispatched = _dispatch_lines(caplog)
    assert [(line["provider"], line["locality"]) for line in dispatched] == [
        ("openai:first", "remote"), ("openai:second", "local")]
    assert [line["attempt_id"] for line in dispatched] == [row["metadata"]["attempt_id"] for row in (failed, answered)]
    assert [line["attempt_id"] for line in dispatched] == [line["attempt_id"] for line in _usage_lines(caplog)]
    assert len({line["attempt_id"] for line in dispatched}) == 2
    for line in dispatched:
        assert set(line) == DISPATCH_FIELDS
        assert line["correlation_id"] == attribution["correlation_id"]
        assert line["record_labels"] == {"visual_session_id": x.session.session_id}


@pytest.mark.asyncio
async def test_no_visual_content_reaches_any_attribution_sink(inference, caplog):
    # rv-3712-1 condition 5 as amended by rv-3712-1a: checked at the sinks
    # (store record, usage line, returned attribution, and the dispatch line
    # rv-3712-1b adds), with a failed attempt whose error text carries a
    # sentinel.
    x = inference
    _sentinel_screen(x)
    x.state.answer = {"action": None, "answer": ANSWER_SENTINEL}
    store = _store(x)
    caplog.set_level(logging.INFO, logger="kestrel_sovereign.llm.service")
    client = _failing_first_route(x)
    try:
        with x.h.bind(x.ctx):
            result = await x.planner.plan(x.ctx, x.session.session_id, f"Read {PROMPT_SENTINEL}")
    finally:
        await client.close()
    assert result["answer"] == ANSWER_SENTINEL  # the caller still gets its answer
    rows = _rows(store)
    assert len(rows) == 2
    for row in rows:
        assert row["system_prompt"] is None
        assert row["user_prompt"] is None
        assert _contains_private(row) == []
    assert _contains_private(_usage_lines(caplog)) == []
    assert len(_dispatch_lines(caplog)) == 2
    assert _contains_private(_dispatch_lines(caplog)) == []
    assert _contains_private(result["attribution"]) == []


@pytest.mark.asyncio
async def test_step_rows_carry_the_action_and_a_repeat_is_not_retained(inference):
    x = inference
    store = _store(x)
    x.state.answer = {"action": None, "answer": "Finished"}
    with x.h.bind(x.ctx):
        first = await step(x, x.ctx, x.session.session_id)
        repeat = await step(x, x.ctx, x.session.session_id)
    (row,) = _rows(store)  # the repeat never plans or sends the screenshot again
    assert row["metadata"]["record_labels"]["visual_action_id"] == "stable-step"
    assert row["metadata"]["correlation_id"] == first["attribution"]["correlation_id"]
    assert first["attribution_state"] == "first_call"
    assert (repeat["attribution"], repeat["attribution_state"]) == (None, "not_retained")


@pytest.mark.asyncio
async def test_step_id_that_is_not_a_token_still_plans_without_an_action_label(inference):
    # A finished step never builds an ActionRequest, so its ID need not be an
    # SDK token. Labelling must not turn such a step into a failure.
    x = inference
    store = _store(x)
    x.state.answer = {"action": None, "answer": "Finished"}
    with x.h.bind(x.ctx):
        result = await step(x, x.ctx, x.session.session_id, identifier="step one")
    assert result["state"] == "finished" and result["attribution"]["provider"] == "openai:first"
    (row,) = _rows(store)
    assert "visual_action_id" not in row["metadata"]["record_labels"]
    assert row["metadata"]["correlation_id"] == result["attribution"]["correlation_id"]


@pytest.mark.asyncio
async def test_unstamped_response_is_unknown_never_the_requested_model(inference):
    # rv-3712-1 condition 1: never filled from model_override or configuration.
    x = inference

    class Unstamped:
        async def generate_with_messages(self, **kwargs):
            return SimpleNamespace(content=json.dumps({"action": None, "answer": "done"}))

    with x.h.bind(x.ctx):
        result = await VisualInference(x.h.runtime, Unstamped()).plan(
            x.ctx, x.session.session_id, "inspect", model_override="configured-visual-model")
    attribution = result["attribution"]
    assert {key: attribution[key] for key in ("provider", "model", "locality")} == {
        "provider": "unknown", "model": "unknown", "locality": "unknown"}


@pytest.mark.parametrize("provider_name,route,expected", [
    (REMOTE_ROUTE_NAME, None, "remote"),
    ("openai:api", {"is_local": True}, "local"),
    ("openai:api", {"is_local": False}, "remote"),
    ("openai:api", {"is_local": "yes"}, "remote"),
    ("openai:api", {}, "remote"),
    ("openai:api", None, "unknown"),
])
def test_attempt_locality_is_local_only_for_a_local_route(provider_name, route, expected):
    # rv-3712-1 condition 2: actual, from the route that ran; unknown is
    # never reported as local.
    assert LLMService._attempt_locality(provider_name, route) == expected


@pytest.mark.parametrize("labels", [
    [("visual_session_id", "s")],
    (("visual_session_id", "has space"),),
    (("Visual", "s"),),
    (("correlation_id", "s"),),
    (("visual_task_id", "s"),),
    (("visual_session_id", "s"), ("visual_session_id", "t")),
    (("visual_session_id",),),
    (("visual_session_id", ""),),
    (("visual_session_id", "x" * 257),),
])
def test_record_labels_hold_only_identifiers(labels):
    with pytest.raises(ValueError):
        LLMInvocationContext(record_labels=labels)


def test_record_labels_never_come_from_ambient_context():
    ambient = LLMInvocationContext(record_labels=(("visual_session_id", "ambient"),))
    assert resolve_invocation_context(LLMInvocationContext(), ambient=ambient).record_labels == ()
    explicit = LLMInvocationContext(record_labels=(("visual_session_id", "explicit"),))
    assert resolve_invocation_context(explicit, ambient=ambient).record_labels == explicit.record_labels


@pytest.mark.asyncio
async def test_caller_metadata_cannot_replace_fields_the_service_writes(inference, caplog):
    # Locality, the attempt key and the labels belong to the service: caller
    # metadata naming them does not change what the row and usage line say.
    x = inference
    store = _store(x)
    caplog.set_level(logging.INFO, logger="kestrel_sovereign.llm.service")
    labels = (("visual_session_id", "real-session"),)
    await x.service._finalize_successful_invocation(
        LLMResponse(content="answer", input_tokens=1, output_tokens=1), "openai:api", "gpt-4o",
        path="generate", invocation_context=LLMInvocationContext(correlation_id="real-corr", record_labels=labels),
        metadata={"locality": "local", "attempt_id": "forged", "record_labels": {"visual_session_id": "forged"}},
        locality="remote", attempt_id="real-attempt",
    )
    (row,) = _rows(store)
    metadata = row["metadata"]
    assert (metadata["locality"], metadata["attempt_id"]) == ("remote", "real-attempt")
    assert metadata["record_labels"] == {"visual_session_id": "real-session"}
    (line,) = _usage_lines(caplog)
    assert (line["locality"], line["attempt_id"]) == ("remote", "real-attempt")
    assert line["record_labels"] == {"visual_session_id": "real-session"}


@pytest.mark.asyncio
async def test_a_cancelled_attempt_leaves_its_dispatch_line_and_no_row(inference, caplog):
    # rv-3712-1b condition 7: the plan is cancelled (as its own time limit
    # would) while the route is answering. The #2550 contract stands: no row,
    # no usage line. The dispatch line says the screenshot went to the route.
    x = inference
    store = _store(x)
    caplog.set_level(logging.INFO, logger="kestrel_sovereign.llm.service")
    answering = asyncio.Event()
    x.state.during_response = answering.wait  # never set: the route stays mid-answer
    with x.h.bind(x.ctx):
        task = asyncio.create_task(x.planner.plan(x.ctx, x.session.session_id, "inspect"))
        while not x.posts:
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert [host for host, _ in x.posts] == ["first.test"]
    (dispatched,) = _dispatch_lines(caplog)
    assert (dispatched["provider"], dispatched["locality"]) == ("openai:first", "local")
    assert dispatched["record_labels"] == {"visual_session_id": x.session.session_id}
    assert _rows(store) == [] and _usage_lines(caplog) == []


@pytest.mark.asyncio
async def test_an_attempt_that_loses_authority_after_answering_leaves_its_dispatch_line_and_no_row(
        inference, caplog):
    # rv-3712-1b condition 7: the provider answers, but by then the
    # screenshot is past its freshness window, so the plan's execution
    # authority is gone. Nothing is accounted after custody loss; the dispatch
    # line still names the route the screenshot went to.
    x = inference
    store = _store(x)
    caplog.set_level(logging.INFO, logger="kestrel_sovereign.llm.service")
    runtime = x.planner.runtime
    now = runtime._now

    async def age_the_screenshot():
        runtime._now = lambda: now() + timedelta(seconds=120)

    x.state.during_response = age_the_screenshot
    with x.h.bind(x.ctx), pytest.raises(ExecutionAuthorityError):
        await x.planner.plan(x.ctx, x.session.session_id, "inspect")
    assert [host for host, _ in x.posts] == ["first.test"]
    (dispatched,) = _dispatch_lines(caplog)
    assert dispatched["provider"] == "openai:first"
    assert _rows(store) == [] and _usage_lines(caplog) == []


@pytest.mark.asyncio
async def test_an_attempt_refused_by_its_guards_writes_no_dispatch_line(inference, caplog):
    # rv-3712-1b condition 2: the line comes after the guards. An attempt
    # its execution admission refuses was never dispatched.
    x = inference
    store = _store(x)
    caplog.set_level(logging.INFO, logger="kestrel_sovereign.llm.service")
    route = x.service.providers[0]

    async def refuse():
        raise ExecutionAuthorityError("synthetic admission refusal")

    adapter_ran = []

    async def attempt():
        adapter_ran.append(True)

    with x.h.bind(x.ctx), bind_native_execution_admission(refuse), pytest.raises(ExecutionAuthorityError):
        await x.service._run_provider_attempt(
            attempt(), route["name"], "gpt-4o", path="generate",
            invocation_context=LLMInvocationContext(record_labels=(("visual_session_id", "s"),)), route=route)
    assert adapter_ran == []
    assert _dispatch_lines(caplog) == [] and _rows(store) == [] and _usage_lines(caplog) == []
