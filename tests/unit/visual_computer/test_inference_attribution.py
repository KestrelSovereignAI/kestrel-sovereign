"""Which route saw a visual observation (#3712, rulings rv-3712-1 and rv-3712-1a).

The real router and OpenAI image transport run against a scripted model
server. These prove the attribution and telemetry contract, not that a live
model sees pixels.
"""
import asyncio
import base64
import inspect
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
from kestrel_sovereign.privacy import PRIVACY_PRESETS
from kestrel_sovereign.visual_computer.inference import VisualInference
from tests.unit.visual_computer.test_inference import PNG, recording_store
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


# Any well-formed label value, for tests of the LLM layer alone.
DIGEST = "hmac:v1:" + "0" * 64
OTHER_DIGEST = "hmac:v1:" + "f" * 64


def _digest(x, kind, identifier):
    """The row's stand-in for a visual ID: the custody repository's digest."""
    digest = x.h.runtime.repository.attribution_label(kind, identifier)
    assert digest is not None and identifier not in digest
    return digest


class _RecordingService:
    """A stand-in LLM service whose model-call rows are written."""

    def attribution_record_refusal(self):
        return None

    def correlation_record(self, correlation_id):
        from kestrel_sovereign.llm.service import CorrelationRecord

        return CorrelationRecord("first_call", "some")


def _store(x):
    store = recording_store()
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


# Every check a declared, discovered OpenAI route passes, and the payload check.
ADMITTED = ["route_declared", "transport_format", "adapter_attach", "model_discovered", "payload_carries_image"]

# rv-3712-1b condition 4 as amended by rv-3712-1c: no caller labels on any line.
DISPATCH_FIELDS = {"attempt_id", "provider", "model", "path", "locality", "correlation_id"}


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
    # rv-3712-2: the format the request carried and the checks that admitted it.
    assert (attribution["image_transport"], attribution["vision_admission"]) == ("openai_image_url", ADMITTED)
    (row,) = _rows(store)
    assert row["provider"] == "openai:first" and row["success"] is True
    assert (row["metadata"]["image_transport"], row["metadata"]["vision_admission"]) == (
        "openai_image_url", ADMITTED)
    assert row["metadata"]["correlation_id"] == attribution["correlation_id"]
    assert row["metadata"]["locality"] == "local"
    # visual_plan proposes; it owns no action ID. The row holds the session's
    # digest, never the ID (rv-3712-1d).
    assert row["metadata"]["record_labels"] == {
        "visual_session_id": _digest(x, "visual_session_id", x.session.session_id)}
    (line,) = _usage_lines(caplog)
    assert line["correlation_id"] == attribution["correlation_id"]
    assert line["locality"] == "local" and "record_labels" not in line  # rv-3712-1c: the row only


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
        assert row["metadata"]["record_labels"]["visual_session_id"] == _digest(
            x, "visual_session_id", x.session.session_id)
    assert [line["locality"] for line in _usage_lines(caplog)] == ["remote", "local"]
    # rv-3712-1b: one dispatch line per attempt, each joined by attempt_id to
    # the row and usage line its attempt left.
    dispatched = _dispatch_lines(caplog)
    assert [(line["provider"], line["locality"]) for line in dispatched] == [
        ("openai:first", "remote"), ("openai:second", "local")]
    assert [line["attempt_id"] for line in dispatched] == [row["metadata"]["attempt_id"] for row in (failed, answered)]
    assert len({line["attempt_id"] for line in dispatched}) == 2
    # rv-3712-1c condition 5: each line shares correlation_id and attempt_id
    # with its attempt's row, which is the only sink that holds the labels.
    for row, dispatch_line, usage_line in zip((failed, answered), dispatched, _usage_lines(caplog), strict=True):
        key = (row["metadata"]["correlation_id"], row["metadata"]["attempt_id"])
        assert (dispatch_line["correlation_id"], dispatch_line["attempt_id"]) == key
        assert (usage_line["correlation_id"], usage_line["attempt_id"]) == key
        assert key[0] == attribution["correlation_id"]
        assert set(dispatch_line) == DISPATCH_FIELDS and "record_labels" not in usage_line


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
        # rv-3712-2 condition 6: the image fields are enumerated values on
        # every attempt's row, the failed one that received the image too.
        assert (row["metadata"]["image_transport"], row["metadata"]["vision_admission"]) == (
            "openai_image_url", ADMITTED)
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
    assert row["metadata"]["record_labels"]["visual_action_id"] == _digest(x, "visual_action_id", "stable-step")
    assert row["metadata"]["correlation_id"] == first["attribution"]["correlation_id"]
    assert first["attribution_state"] == "first_call"
    assert (repeat["attribution"], repeat["attribution_state"]) == (None, "not_retained")


@pytest.mark.asyncio
async def test_step_id_that_is_not_a_token_is_labelled_by_its_digest(inference):
    # A finished step never builds an ActionRequest, so its ID need not be an
    # SDK token. Its digest is a valid label all the same.
    x = inference
    store = _store(x)
    x.state.answer = {"action": None, "answer": "Finished"}
    with x.h.bind(x.ctx):
        result = await step(x, x.ctx, x.session.session_id, identifier="step one")
    assert result["state"] == "finished" and result["attribution"]["provider"] == "openai:first"
    (row,) = _rows(store)
    assert row["metadata"]["record_labels"]["visual_action_id"] == _digest(x, "visual_action_id", "step one")
    assert row["metadata"]["correlation_id"] == result["attribution"]["correlation_id"]


@pytest.mark.asyncio
async def test_unstamped_response_is_unknown_never_the_requested_model(inference):
    # rv-3712-1 condition 1: never filled from model_override or configuration.
    x = inference

    class Unstamped(_RecordingService):
        async def generate_with_messages(self, **kwargs):
            return SimpleNamespace(content=json.dumps({"action": None, "answer": "done"}))

    with x.h.bind(x.ctx):
        result = await VisualInference(x.h.runtime, Unstamped()).plan(
            x.ctx, x.session.session_id, "inspect", model_override="configured-visual-model")
    attribution = result["attribution"]
    assert {key: attribution[key] for key in (
        "provider", "model", "locality", "image_transport", "vision_admission")} == {
        "provider": "unknown", "model": "unknown", "locality": "unknown",
        "image_transport": "unknown", "vision_admission": "unknown"}


@pytest.mark.asyncio
@pytest.mark.parametrize("stamp", [
    {"image_transport": "IMAGE-SENTINEL-3712", "vision_admission": ["route_declared"]},
    {"image_transport": "openai_image_url", "vision_admission": ["the model said yes"]},
    {"image_transport": "openai_image_url", "vision_admission": "route_declared"},
], ids=["unknown-transport", "unknown-check", "not-a-list"])
async def test_an_image_stamp_outside_the_closed_sets_is_unknown(inference, stamp):
    # rv-3712-2 condition 6: enumerated values only, never passed through.
    x = inference

    class Stamped(_RecordingService):
        async def generate_with_messages(self, **kwargs):
            return SimpleNamespace(content=json.dumps({"action": None, "answer": "done"}),
                                   provider="openai:first", model="gpt-4o", locality="local", **stamp)

    with x.h.bind(x.ctx):
        result = await VisualInference(x.h.runtime, Stamped()).plan(x.ctx, x.session.session_id, "inspect")
    attribution = result["attribution"]
    expected_transport = "openai_image_url" if stamp["image_transport"] == "openai_image_url" else "unknown"
    expected_checks = ["route_declared"] if stamp["vision_admission"] == ["route_declared"] else "unknown"
    assert (attribution["image_transport"], attribution["vision_admission"]) == (expected_transport, expected_checks)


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
    [("visual_session_id", DIGEST)],
    (("visual_session_id", "raw-session-id"),),  # rv-3712-1d: an ID is never a label value
    (("visual_session_id", "hmac:v1:" + "0" * 63),),
    (("visual_session_id", "hmac:v1:" + "A" * 64),),
    (("visual_session_id", "hmac:v2:" + "0" * 64),),
    (("visual_session_id", DIGEST + "\n"),),
    (("visual_session_id", b"hmac:v1:" + b"0" * 64),),
    (("Visual", DIGEST),),
    (("correlation_id", DIGEST),),
    (("visual_task_id", DIGEST),),
    (("visual_session_id", DIGEST), ("visual_session_id", OTHER_DIGEST)),
    (("visual_session_id",),),
    (("visual_session_id", ""),),
])
def test_record_labels_hold_only_digests_under_closed_keys(labels):
    with pytest.raises(ValueError):
        LLMInvocationContext(record_labels=labels)


def test_record_labels_accept_a_digest_under_each_key():
    labels = (("visual_session_id", DIGEST), ("visual_action_id", OTHER_DIGEST))
    assert LLMInvocationContext(record_labels=labels).record_labels == labels


def test_record_labels_never_come_from_ambient_context():
    ambient = LLMInvocationContext(record_labels=(("visual_session_id", DIGEST),))
    assert resolve_invocation_context(LLMInvocationContext(), ambient=ambient).record_labels == ()
    explicit = LLMInvocationContext(record_labels=(("visual_session_id", OTHER_DIGEST),))
    assert resolve_invocation_context(explicit, ambient=ambient).record_labels == explicit.record_labels


@pytest.mark.asyncio
async def test_caller_metadata_cannot_replace_fields_the_service_writes(inference, caplog):
    # Locality, the attempt key and the labels belong to the service: caller
    # metadata naming them does not change what the row and usage line say.
    x = inference
    store = _store(x)
    caplog.set_level(logging.INFO, logger="kestrel_sovereign.llm.service")
    labels = (("visual_session_id", DIGEST),)
    await x.service._finalize_successful_invocation(
        LLMResponse(content="answer", input_tokens=1, output_tokens=1), "openai:api", "gpt-4o",
        path="generate", invocation_context=LLMInvocationContext(correlation_id="real-corr", record_labels=labels),
        metadata={"locality": "local", "attempt_id": "forged", "record_labels": {"visual_session_id": "forged"}},
        locality="remote", attempt_id="real-attempt",
    )
    (row,) = _rows(store)
    metadata = row["metadata"]
    assert (metadata["locality"], metadata["attempt_id"]) == ("remote", "real-attempt")
    assert metadata["record_labels"] == {"visual_session_id": DIGEST}
    (line,) = _usage_lines(caplog)
    assert (line["locality"], line["attempt_id"]) == ("remote", "real-attempt")
    assert "record_labels" not in line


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
    assert "record_labels" not in dispatched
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
            invocation_context=LLMInvocationContext(record_labels=(("visual_session_id", DIGEST),)), route=route)
    assert adapter_ran == []
    assert _dispatch_lines(caplog) == [] and _rows(store) == [] and _usage_lines(caplog) == []


@pytest.mark.asyncio
async def test_a_dispatch_line_that_cannot_be_written_closes_the_attempt(inference, monkeypatch):
    # The line is written inside the guard block: if writing it fails, the
    # attempt is refused like any guard refusal and its coroutine is closed,
    # never left un-awaited.
    x = inference
    route = x.service.providers[0]

    def unwritable(*args, **kwargs):
        raise RuntimeError("synthetic logging failure")

    monkeypatch.setattr(x.service, "_log_attempt_dispatch", unwritable)
    adapter_ran = []

    async def adapter_call():
        adapter_ran.append(True)

    attempt = adapter_call()
    with x.h.bind(x.ctx), pytest.raises(RuntimeError, match="synthetic logging failure"):
        await x.service._run_provider_attempt(
            attempt, route["name"], "gpt-4o", path="generate",
            invocation_context=LLMInvocationContext(), route=route)
    assert adapter_ran == [] and inspect.getcoroutinestate(attempt) == inspect.CORO_CLOSED


async def _gated_store(x, tmp_path, privacy_mode, failure):
    """A real SQLite observability store under ``privacy_mode``'s own gate.

    ``None`` binds no privacy provider, the store's legacy pass-through. Its
    second write, the answering attempt's after a failed first route, raises
    ``failure``; every other write goes through. A failure on the first write
    would latch the store as failing and refuse the fallback route its
    screenshot (#4699), so the answer whose row fails is the one that proceeds.
    ``failure=None`` fails no write.
    """
    from kestrel_sovereign.a2a.stores.unified.observability_store import (
        ObservabilityStore,
    )
    from kestrel_sovereign.privacy import get_privacy_preset
    from kestrel_sovereign.storage.db.sqlite import SQLiteBackend

    backend = SQLiteBackend(str(tmp_path / "observability.db"))
    await backend.connect()
    store = ObservabilityStore(backend)
    await store.initialize()
    if privacy_mode is not None:
        store.set_privacy_config_provider(lambda: get_privacy_preset(privacy_mode))
    write = store.log_llm_call
    writes = []

    async def log_llm_call(**row):
        writes.append(row)
        if failure is not None and len(writes) == 2:
            raise failure
        return await write(**row)

    store.log_llm_call = log_llm_call
    x.service.set_observability_store(store)
    return backend, store


@pytest.mark.asyncio
@pytest.mark.parametrize("privacy_mode", [*sorted(PRIVACY_PRESETS), None],
                         ids=[*sorted(PRIVACY_PRESETS), "no-privacy-provider"])
async def test_no_log_output_carries_a_visual_label_in_any_privacy_mode(inference, caplog, tmp_path, privacy_mode):
    # rv-3712-1c conditions 1, 3 and 5: computer IDs are private metadata.
    # Every log record of a labelled visual step, including a failed attempt
    # and a store that fails to write the answer's row, omits both label values. Each
    # mode runs both of its privacy inputs: the LLM layer's local-only rule
    # and a real store's own gate, which decides what the persisted row keeps.
    x = inference
    preset = PRIVACY_PRESETS[privacy_mode or "normal"]
    x.service.set_force_local_only_provider(lambda: not preset.allows_cloud_llm())
    action_id = "label-sentinel-step-3712"
    backend, store = await _gated_store(x, tmp_path, privacy_mode, RuntimeError(
        f"insert failed for session {x.session.session_id}, action {action_id}"))
    caplog.set_level(logging.DEBUG)
    x.state.answer = {"action": None, "answer": "Finished"}
    client = _failing_first_route(x)  # both routes are local, so every mode may use them
    try:
        with x.h.bind(x.ctx):
            result = await step(x, x.ctx, x.session.session_id, identifier=action_id)
        rows = await backend.fetch_all("SELECT metadata FROM a2a_llm_calls")
    finally:
        await client.close()
        await store.close()
    assert [host for host, _ in x.posts] == ["first.test", "second.test"]
    assert result["attribution"]["provider"] == "openai:second"
    assert len(_dispatch_lines(caplog)) == 2 and len(_usage_lines(caplog)) == 2
    assert any("Observability store failed" in record.getMessage() for record in caplog.records)
    assert result["attribution_state"] == "not_recorded"
    # The answering attempt's row failed to write; the failed one persisted as the
    # mode allows: digests kept in NORMAL, PUBLIC and with no provider bound,
    # passed through the anonymizer in ANONYMOUS, the whole metadata elided
    # where no raw content persists. No mode stores either ID (rv-3712-1d).
    [(metadata,)] = rows
    assert x.session.session_id not in metadata and action_id not in metadata
    stored = json.loads(metadata)
    labels = {"visual_session_id": _digest(x, "visual_session_id", x.session.session_id),
              "visual_action_id": _digest(x, "visual_action_id", action_id)}
    if preset.is_ephemeral() or preset.uses_temp_storage() or preset.requires_deidentification():
        assert "record_labels" not in stored
    elif preset.requires_anonymization():
        assert set(stored["record_labels"]) == set(labels)
    else:
        assert stored["record_labels"] == labels
    # aiosqlite's DEBUG tracer echoes every SQL parameter it binds, the
    # visual repository's raw action ID included. That is a store-wide
    # exposure outside the LLM layer, tracked in #3998 and
    # stated in the runtime doc. Only that tracer is set aside, and
    # only at DEBUG: an aiosqlite warning or error, and every other logger,
    # Kestrel's at DEBUG included, is held to the rule.
    records = [record for record in caplog.records
               if not (record.name.startswith("aiosqlite") and record.levelno == logging.DEBUG)]
    logged = "".join(record.getMessage() + str(record.exc_info) + str(record.exc_text) for record in records)
    assert x.session.session_id not in logged
    assert action_id not in logged
    # Nor their digests: rv-3712-1c keeps labels off every log line.
    assert labels["visual_session_id"] not in logged
    assert labels["visual_action_id"] not in logged


@pytest.mark.asyncio
async def test_a_known_session_finds_its_rows_through_the_digest_helper(inference, tmp_path):
    # rv-3712-1d: rows hold digests, so an operator who knows a session ID
    # finds that session's attempts by computing its digest, and nothing else.
    x = inference
    backend, store = await _gated_store(x, tmp_path, "normal", None)
    client = _failing_first_route(x)
    try:
        with x.h.bind(x.ctx):
            await x.planner.plan(x.ctx, x.session.session_id, "inspect")
            await x.planner.plan(x.ctx, x.session.session_id, "inspect")
        rows = [json.loads(metadata) for (metadata,) in
                await backend.fetch_all("SELECT metadata FROM a2a_llm_calls")]
    finally:
        await client.close()
        await store.close()
    wanted = x.h.runtime.repository.attribution_label("visual_session_id", x.session.session_id)
    found = [row for row in rows if row["record_labels"]["visual_session_id"] == wanted]
    # Three attempts, each with its row: a failed and an answered one, then
    # an answer.
    assert len(found) == len(rows) == 3
    assert x.h.runtime.repository.attribution_label("visual_session_id", "another-session") != wanted
    assert x.h.runtime.repository.attribution_label("visual_action_id", x.session.session_id) != wanted


@pytest.mark.asyncio
async def test_the_digest_is_the_ruled_construction(inference):
    # rv-3712-1d pins the format, so an operator can recompute it: hmac:v1:
    # and HMAC-SHA256 under the custody key of a domain tag and [kind, id].
    import hashlib
    import hmac

    repository = inference.h.runtime.repository
    await repository.ensure_initialized()
    message = b"llm-attribution-label-v1\0" + json.dumps(["visual_action_id", "step one"]).encode()
    expected = "hmac:v1:" + hmac.new(repository._key, message, hashlib.sha256).hexdigest()
    assert repository.attribution_label("visual_action_id", "step one") == expected


def test_no_custody_key_means_no_digest():
    from kestrel_sovereign.visual_computer.repository import VisualCustodyRepository

    assert VisualCustodyRepository(db=None).attribution_label("visual_session_id", "s") is None


@pytest.mark.asyncio
async def test_a_label_without_a_digest_is_omitted_never_written_raw(inference, monkeypatch):
    x = inference
    store = _store(x)
    monkeypatch.setattr(x.h.runtime.repository, "attribution_label", lambda kind, identifier: None)
    with x.h.bind(x.ctx):
        result = await x.planner.plan(x.ctx, x.session.session_id, "inspect")
    (row,) = _rows(store)
    assert "record_labels" not in row["metadata"]
    assert row["metadata"]["correlation_id"] == result["attribution"]["correlation_id"]


STORE_TEXT_SENTINEL = "STORE-TEXT-SENTINEL-3712"


@pytest.mark.asyncio
@pytest.mark.parametrize(("context", "withheld"), [
    (LLMInvocationContext(record_labels=(("visual_session_id", DIGEST),)), True),
    (LLMInvocationContext(redact_content=True), True),
    (LLMInvocationContext(), False),
], ids=["labels-only", "redaction-only", "neither"])
async def test_a_failed_store_write_names_only_the_class_when_the_row_is_private(
    inference, caplog, context, withheld,
):
    # Review P3-1: each half of the store-failure guard on its own. A row with
    # private labels, or with redacted content, is reported by the exception
    # class, because the store's text can echo the row; any other row keeps
    # the full text, as before #3712.
    x = inference
    store = _store(x)
    store.log_llm_call.side_effect = RuntimeError(f"could not insert {STORE_TEXT_SENTINEL}")
    caplog.set_level(logging.WARNING)
    await x.service._log_llm_call(
        provider="openai:first", model="gpt-4o", duration_ms=1, success=True,
        metadata={}, invocation_context=context,
    )
    [warning] = [record.getMessage() for record in caplog.records
                 if record.getMessage().startswith("Observability store failed")]
    if withheld:
        assert warning == "Observability store failed for LLM call: RuntimeError"
    else:
        assert STORE_TEXT_SENTINEL in warning
