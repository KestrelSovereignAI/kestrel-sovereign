"""A provider's 400 ends a visual step ``failed`` / ``request_rejected``
(#4714, ruling rv-4714-1).

The provider answered the request, so the plan saw its own end. The marker
is set at the one non-streaming raise that reports a 400 at once; the visual
classifier reads it only on an exact ``LLMServiceError``. ``image_sent``
comes from the plan's attempt rows and is ``unknown`` when it has none.
"""

import pytest
from kestrel_sdk.resources import ResourceUnsupported

from kestrel_sovereign.llm.image_transport import LEASE_MODEL_EVIDENCE, NOT_SENT
from kestrel_sovereign.llm.invocation_context import LLMInvocationContext
from kestrel_sovereign.llm.retry import (
    REQUEST_REJECTED_ATTR,
    mark_request_rejected,
    request_rejected,
    routes_spent,
)
from kestrel_sovereign.llm.service import CorrelationRecord, LLMServiceError
from kestrel_sovereign.llm.streaming import LLMStreamingError
from kestrel_sovereign.visual_computer.step import PlanFailure, PlanningRecord
from tests.unit.test_lease_stream_images_4583 import (
    _cold_model_cache as _cold_model_cache,  # noqa: PLC0414 - autouse fixture reexport
)
from tests.unit.visual_computer.test_attribution_store_4699 import _Store
from tests.unit.visual_computer.test_inference import (
    inference as inference,  # noqa: PLC0414 - explicit pytest fixture reexport
)
from tests.unit.visual_computer.test_inference_attribution import _store
from tests.unit.visual_computer.test_step_failed_4709 import (
    FAILED,
    PIN,
    _a_new_id_completes,
    _intent,
    _marked,
    _MarkedSubclass,
    _pinned,
    _record,
    _replays,
    _spy_walk,
    _stays_planning,
    _step,
    _transports,
)

REJECTED = "Request rejected by openai:first: BadRequestError"


def _rejected(error=None):
    return mark_request_rejected(error if error is not None else LLMServiceError(REJECTED))


def _wrapped(wrapper):
    try:
        try:
            raise _rejected()
        except LLMServiceError as marked:
            raise wrapper from marked
    except Exception as error:
        return error


# ------------------------------------------------------------ the step


@pytest.mark.asyncio
async def test_a_provider_rejection_ends_the_step_request_rejected(inference, monkeypatch):
    """The walked route's 400 is raised at once and marked; the route's row
    says the screenshot went, so ``some`` (rv-4714-1). Before #4714 this
    step stayed planning."""
    x = inference
    store = _store(x)
    raised = _spy_walk(x, monkeypatch)
    x.state.error = "rejected"
    with pytest.raises(ResourceUnsupported) as failed:
        await _step(x)
    x.state.error = None
    assert str(failed.value) == FAILED and failed.value.__cause__ is None
    assert str(raised[0]).startswith("Request rejected by openai:first")
    assert request_rejected(raised[0]) and not routes_spent(raised[0])
    # Nothing falls back after a 400.
    assert [host for host, _ in x.posts] == ["first.test"] and x.h.adapter.effects == 0
    assert len(_transports(store)) == 1 and _transports(store)[0] != NOT_SENT
    record = await _record(x)
    assert type(record) is PlanningRecord
    assert (record.state, record.reason, record.refused_check, record.image_sent) == (
        "failed", "request_rejected", None, "some")
    assert not await x.h.repository.has_pending_actions(x.h.runtime.scope(x.ctx), x.session.session_id)
    await _replays(x, PlanFailure("request_rejected", "some"))
    await _a_new_id_completes(x)


@pytest.mark.asyncio
async def test_a_pinned_routes_rejection_ends_the_step_request_rejected(inference, monkeypatch):
    """A pinned route's 400 takes the same raise, before the selection's own
    failure handler (rv-4714-1: the pinned 400 flips)."""
    x = inference
    raised = _spy_walk(x, monkeypatch)
    x.state.error = "rejected"
    with pytest.raises(ResourceUnsupported):
        await _step(x, planner=_pinned(x))
    x.state.error = None
    assert str(raised[0]).startswith(f"Request rejected by {PIN}") and request_rejected(raised[0])
    assert [host for host, _ in x.posts] == ["first.test"]
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "request_rejected", "some")
    await _replays(x, PlanFailure("request_rejected", "some"))


@pytest.mark.asyncio
async def test_a_rejection_with_no_row_says_unknown(inference, monkeypatch):
    """A 400 means the request went out. With no attempt row to say what it
    carried, the record says ``unknown``, never ``none`` (rv-4714-1)."""
    x = inference
    monkeypatch.setattr(x.service, "_note_correlation", lambda *args, **kwargs: None)
    x.state.error = "rejected"
    with pytest.raises(ResourceUnsupported):
        await _step(x)
    x.state.error = None
    assert [host for host, _ in x.posts] == ["first.test"]
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "request_rejected", "unknown")
    await _replays(x, PlanFailure("request_rejected", "unknown"))


@pytest.mark.asyncio
async def test_a_rejection_whose_row_failed_to_write_says_unknown(inference):
    """The rejected attempt's row failed, so whether the screenshot went is
    unknown (rv-4709-1a's rule for a failed row)."""
    x = inference
    x.service.set_observability_store(_Store(failing=True))
    x.state.error = "rejected"
    with pytest.raises(ResourceUnsupported):
        await _step(x)
    x.state.error = None
    assert [host for host, _ in x.posts] == ["first.test"]
    record = await _record(x)
    assert (record.state, record.reason, record.image_sent) == ("failed", "request_rejected", "unknown")


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    LLMServiceError(REJECTED),
    _rejected(_MarkedSubclass(REJECTED)),
    _wrapped(LLMServiceError("wrapped")),
    _wrapped(RuntimeError("wrapped")),
], ids=["unmarked-same-text", "marked-subclass", "wrapped-by-service-error", "wrapped-by-other"])
async def test_only_the_marked_rejection_itself_ends_the_step_failed(inference, monkeypatch, error):
    """No message matching, no cause, no subclass or wrapper (rv-4714-1)."""
    x = inference

    async def walk_raises(**kwargs):
        raise error

    monkeypatch.setattr(x.service, "generate_with_messages", walk_raises)
    with pytest.raises(ResourceUnsupported) as failed:
        await _step(x)
    assert type(failed.value) is ResourceUnsupported
    await _stays_planning(x)


@pytest.mark.asyncio
async def test_a_streaming_rejection_carries_no_marker(inference):
    """The streaming walks stay unmarked until a visual path streams
    (rv-4714-1, case 4)."""
    x = inference
    x.state.error = "rejected"
    with pytest.raises(LLMStreamingError) as failed:
        async for _ in x.service.stream_with_messages(
                messages=[{"role": "user", "content": "hello"}], model_override=PIN):
            pass
    x.state.error = None
    assert REQUEST_REJECTED_ATTR not in vars(failed.value) and not request_rejected(failed.value)


# ------------------------------------------------------------ the record


@pytest.mark.parametrize("image_sent", ["none", "some", "unknown"])
def test_a_request_rejected_record_takes_every_image_state(image_sent):
    failure = PlanFailure("request_rejected", image_sent)
    record = PlanningRecord(intent=_intent(), session_sha256="1" * 64, state="failed",
                            reason=failure.reason, image_sent=failure.image_sent)
    assert PlanningRecord.model_validate_json(record.model_dump_json()) == record


def test_a_request_rejected_record_names_no_refused_check():
    with pytest.raises(ValueError):
        PlanFailure("request_rejected", "some", LEASE_MODEL_EVIDENCE)


# ------------------------------------------------------------ the rows


@pytest.mark.asyncio
async def test_a_written_row_that_sent_nothing_still_counts_as_a_row(inference):
    """Every written row of a record-requiring call is noted, so a call with
    no row is told apart from one whose rows say nothing was sent."""
    x = inference
    context = LLMInvocationContext(correlation_id="corr-plain", require_record=True)
    await x.service._log_llm_call(
        provider="openai:first", model="gpt-4o", duration_ms=1, success=False,
        invocation_context=context, metadata={"image_transport": NOT_SENT},
    )
    assert x.service.correlation_record("corr-plain") == CorrelationRecord("first_call", "none", has_rows=True)
    assert x.service.correlation_record("corr-never") == CorrelationRecord("first_call", "none", has_rows=False)


# ------------------------------------------------------------ the marker


def test_a_marked_plain_service_error_is_rejected_whatever_the_markers_value():
    marked = _rejected()
    assert request_rejected(marked)
    setattr(marked, REQUEST_REJECTED_ATTR, None)
    assert request_rejected(marked)


@pytest.mark.parametrize("error", [
    LLMServiceError(REJECTED),
    _rejected(_MarkedSubclass(REJECTED)),
    _rejected(RuntimeError(REJECTED)),
    _rejected(LLMStreamingError(REJECTED)),
    _marked(LLMServiceError("All providers failed")),
], ids=["unmarked", "marked-subclass", "marked-other-type", "marked-streaming", "routes-spent"])
def test_nothing_else_is_a_rejection(error):
    assert not request_rejected(error)


def test_a_rejection_is_not_a_spent_walk():
    assert not routes_spent(_rejected())
