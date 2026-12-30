"""A managed lease admits a visual call only on its provider's statement about
the served model (#4698; rulings rv-3712-3 condition 6 and rv-4698-1).

The statement is ``InferenceLease.model_statement`` from the SDK
(kestrel-sovereign-sdk#172). These tests drive the real ``LLMService`` lease
route, the real strict image gate and the real lease coordinator; only each
wire call is replaced.

- The gate admits a lease image only when the lease is exactly the SDK's
  ``InferenceLease`` and ``accepts_input(IMAGE) is True``. A lease that stated
  nothing is refused as ``lease_model_evidence``; one whose statement leaves
  images out is refused as ``lease_model_statement``. The shared model cache
  is never read on the lease route, and ``basis`` is recorded, never weighed.
- An admitted attempt is held to its payload (``payload_carries_image``) and
  its row records the transport and every check that ran.
- The route takes its statement from the READY lease it holds, so a READY
  result with no statement clears it.
- A persisted statement is rebuilt through the SDK constructor and never
  admits; one the constructor refuses counts as absent (rv-4698-2). On
  restore, the re-fetched READY lease governs, and a difference is logged by
  kind, before the persisted record is overwritten.
- A vision request against a statement that leaves images out shows as a fixed
  value in the backend status.
- A lease's 400, as ``retry.is_provider_bad_request`` reads it, is marked as
  the provider rejecting the request (rv-4714-1); nothing else is, and the
  streaming lease path stays unmarked.
"""

from __future__ import annotations

import copy
import dataclasses
from unittest.mock import AsyncMock

import anthropic
import openai
import pytest
from kestrel_sdk.llm import (
    InferenceInputModality,
    InferenceLease,
    InferenceLeaseState,
    InferenceModelStatement,
    InferenceModelStatementBasis,
    InferenceRoute,
)
from pydantic import SecretStr

from kestrel_sovereign.llm.image_transport import (
    ADAPTER_ATTACH,
    LEASE_MODEL_EVIDENCE,
    LEASE_MODEL_STATEMENT,
    NOT_SENT,
    OPENAI_IMAGE_URL,
    PAYLOAD_CARRIES_IMAGE,
    ROUTE_DECLARED,
    TRANSPORT_FORMAT,
    classify_image_transport,
)
from kestrel_sovereign.llm.inference_leases import InferenceLeaseRecord
from kestrel_sovereign.llm.remote_backend import REMOTE_ROUTE_NAME
from kestrel_sovereign.llm.retry import REQUEST_REJECTED_ATTR, request_rejected
from kestrel_sovereign.llm.service import LLMServiceError, VisionAdmissionRefused
from kestrel_sovereign.llm.model_cache import get_shared_model_cache
from kestrel_sovereign.llm.model_discovery import ModelInfo
from tests.unit.test_inference_lease_coordinator import (
    _coordinator,
    _LLMService,
    _Provider,
    _request,
)
from tests.unit.test_lease_stream_images_4583 import (
    LEASE_MODEL,
    PNG,
    WITH_VISION,
    WITHOUT_VISION,
    _drain,
    _lease,
)
from tests.unit.test_provider_bad_request_4722 import MALFORMED, PLAN_LIMIT, _status_error
from tests.unit.test_lease_stream_images_4583 import (
    _cold_model_cache as _cold_model_cache,  # noqa: PLC0414 - autouse fixture reexport
)
from tests.unit.test_lease_stream_images_4583 import (
    lease_service as lease_service,  # noqa: PLC0414 - fixture reexport
)
from tests.unit.test_vision_admission_3712 import (
    QUESTION,
    _AnsweringLeaseAdapter,
    _BlindFoldAdapter,
    _refusal,
    _rows,
    _seed,
    _store,
)

IMAGE = InferenceInputModality.IMAGE
IMAGE_AND_TEXT = (InferenceInputModality.TEXT, IMAGE)
TEXT_ONLY = (InferenceInputModality.TEXT,)
BEFORE_THE_LEASE_CHECK = [ROUTE_DECLARED, TRANSPORT_FORMAT, ADAPTER_ATTACH]
ADMITTED = [*BEFORE_THE_LEASE_CHECK, LEASE_MODEL_STATEMENT, PAYLOAD_CARRIES_IMAGE]
LEASE_REJECTED_TEXT = (
    "private inference route rejected the request; no cloud fallback was attempted"
)
LEASES_LOGGER = "kestrel_sovereign.llm.inference_leases"


def _statement(lease, modalities, basis=InferenceModelStatementBasis.PROVIDER_CATALOG):
    return InferenceModelStatement(
        lease_id=lease.lease_id, model=lease.model, input_modalities=modalities, basis=basis,
    )


def _stated(lease, modalities=IMAGE_AND_TEXT, basis=InferenceModelStatementBasis.PROVIDER_CATALOG):
    if modalities is None:
        return dataclasses.replace(lease, model_statement=None)
    return dataclasses.replace(lease, model_statement=_statement(lease, modalities, basis))


async def _activate(lease_service, lease, capabilities=WITH_VISION):
    await lease_service.activate(capabilities, lease)
    adapter = _AnsweringLeaseAdapter()
    lease_service.service._remote_adapter = adapter
    return adapter


def _seed_blind(*entries):
    """Discovery entries saying the lease model takes no images."""
    get_shared_model_cache().set([
        ModelInfo(id=model, display_name=model, provider=provider, supports_vision=False)
        for model, provider in entries
    ])


def _wrapped_400():
    try:
        raise RuntimeError("adapter wrapper") from _status_error(openai, 400, MALFORMED)
    except RuntimeError as wrapper:
        return wrapper


async def _a_lease_call_failing_with(lease_service, error):
    service = lease_service.service
    adapter = await _activate(lease_service, _stated(_lease()))
    adapter.get_response = AsyncMock(side_effect=error)
    with pytest.raises(LLMServiceError) as excinfo:
        await service.generate_with_messages(messages=copy.deepcopy(QUESTION), images=[PNG])
    return excinfo.value


# --- the gate on the lease route -------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("basis", list(InferenceModelStatementBasis))
async def test_a_stated_image_admits_a_lease_visual_call_and_records_it(lease_service, basis):
    # Either basis admits alike: core records the basis and never weighs it.
    # Discovery entries saying the model is blind change nothing, even the
    # one in the lease route's own name: the lease route never reads the
    # shared cache (rv-4698-2 item 1).
    _seed_blind((LEASE_MODEL, None), (LEASE_MODEL, "openai"), (LEASE_MODEL, REMOTE_ROUTE_NAME))
    service = lease_service.service
    adapter = await _activate(lease_service, _stated(_lease(), basis=basis))
    store = _store(service)
    response = await service.generate_with_messages(messages=copy.deepcopy(QUESTION), images=[PNG])
    assert response == "seen"
    (sent,) = adapter.sent
    assert classify_image_transport(sent) == OPENAI_IMAGE_URL
    assert lease_service.cloud.calls == 0 and lease_service.touched == ["lease-4583"]
    (row,) = _rows(store)
    assert (row["provider"], row["model"], row["success"]) == (REMOTE_ROUTE_NAME, LEASE_MODEL, True)
    metadata = row["metadata"]
    assert metadata["image_transport"] == OPENAI_IMAGE_URL
    assert metadata["vision_admission"] == ADMITTED
    assert metadata.get("refused_check") is None


@pytest.mark.asyncio
async def test_a_statement_that_leaves_images_out_refuses_by_its_own_check(lease_service):
    # Discovery entries saying the model takes images change nothing, even
    # the one in the lease route's own name: the lease route never reads the
    # shared cache.
    _seed((LEASE_MODEL, None), (LEASE_MODEL, "openai"), (LEASE_MODEL, REMOTE_ROUTE_NAME))
    service = lease_service.service
    adapter = await _activate(lease_service, _stated(_lease(), TEXT_ONLY))
    store = _store(service)
    with pytest.raises(VisionAdmissionRefused) as excinfo:
        await service.generate_with_messages(messages=copy.deepcopy(QUESTION), images=[PNG])
    assert _refusal(excinfo).check == LEASE_MODEL_STATEMENT
    assert adapter.sent == [] and lease_service.cloud.calls == 0
    (row,) = _rows(store)
    assert row["success"] is False
    metadata = row["metadata"]
    assert metadata["image_transport"] == NOT_SENT
    assert metadata["vision_admission"] == BEFORE_THE_LEASE_CHECK
    assert metadata["refused_check"] == LEASE_MODEL_STATEMENT


@pytest.mark.asyncio
async def test_a_lease_that_stated_nothing_is_refused_as_without_evidence(lease_service):
    _seed((LEASE_MODEL, None), (LEASE_MODEL, "openai"), (LEASE_MODEL, REMOTE_ROUTE_NAME))
    service = lease_service.service
    adapter = await _activate(lease_service, _stated(_lease(), None))
    with pytest.raises(VisionAdmissionRefused) as excinfo:
        await service.generate_with_messages(messages=copy.deepcopy(QUESTION), images=[PNG])
    assert _refusal(excinfo).check == LEASE_MODEL_EVIDENCE
    assert adapter.sent == []


class _SubclassedLease(InferenceLease):
    """A provider's lease subclass that answers every modality question yes."""

    def accepts_input(self, modality):
        return True


@pytest.mark.asyncio
async def test_a_lease_that_is_not_exactly_the_sdk_type_is_refused_as_without_evidence(lease_service):
    lease = _subclassed(_stated(_lease(), TEXT_ONLY))
    assert lease.accepts_input(IMAGE) is True
    service = lease_service.service
    adapter = await _activate(lease_service, lease)
    with pytest.raises(VisionAdmissionRefused) as excinfo:
        await service.generate_with_messages(messages=copy.deepcopy(QUESTION), images=[PNG])
    assert _refusal(excinfo).check == LEASE_MODEL_EVIDENCE
    assert adapter.sent == []


@pytest.mark.asyncio
async def test_a_statement_about_the_lease_model_admits_no_other_model(lease_service):
    # The SDK binds a statement to the lease's own model. A call overriding
    # the model sends another one, about which the provider stated nothing.
    service = lease_service.service
    adapter = await _activate(lease_service, _stated(_lease()))
    with pytest.raises(VisionAdmissionRefused) as excinfo:
        await service.generate_with_messages(
            messages=copy.deepcopy(QUESTION), images=[PNG], model_override="another-lease-model")
    assert _refusal(excinfo).check == LEASE_MODEL_EVIDENCE
    assert adapter.sent == [] and lease_service.cloud.calls == 0
    # The lease's own model, named explicitly, is still admitted.
    await service.generate_with_messages(
        messages=copy.deepcopy(QUESTION), images=[PNG], model_override=LEASE_MODEL)
    assert len(adapter.sent) == 1


@pytest.mark.asyncio
async def test_an_admitted_lease_request_that_drops_the_image_is_refused_before_sending(lease_service):
    # The payload check the lease branch skipped while every lease was refused
    # (#4706's note on #4698) runs again once a lease can be admitted.
    service = lease_service.service
    await lease_service.activate(WITH_VISION, _stated(_lease()))
    service._remote_adapter = _BlindFoldAdapter()
    store = _store(service)
    with pytest.raises(VisionAdmissionRefused) as excinfo:
        await service.generate_with_messages(messages=copy.deepcopy(QUESTION), images=[PNG])
    assert _refusal(excinfo).check == PAYLOAD_CARRIES_IMAGE
    (row,) = _rows(store)
    metadata = row["metadata"]
    assert metadata["image_transport"] == NOT_SENT
    assert metadata["vision_admission"] == [*BEFORE_THE_LEASE_CHECK, LEASE_MODEL_STATEMENT]
    assert metadata["refused_check"] == PAYLOAD_CARRIES_IMAGE


@pytest.mark.asyncio
async def test_a_prepared_lease_attempt_is_admitted_through_the_same_gate(lease_service, monkeypatch):
    from tests.unit.test_lease_stream_images_4583 import _turn_formatter

    prepare_attempt, seen = _turn_formatter(monkeypatch, 1_000_000)
    service = lease_service.service
    adapter = await _activate(lease_service, _stated(_lease()))
    store = _store(service)
    await service.generate_with_messages(
        messages=copy.deepcopy(QUESTION), images=[PNG], prepare_attempt=prepare_attempt)
    assert [options["attempt"].route for options in seen] == [REMOTE_ROUTE_NAME]
    (sent,) = adapter.sent
    assert classify_image_transport(sent) == OPENAI_IMAGE_URL
    (row,) = _rows(store)
    assert row["metadata"]["vision_admission"] == ADMITTED


@pytest.mark.asyncio
@pytest.mark.parametrize("rotated", [False, True], ids=["same-route", "rotated-route"])
async def test_a_ready_lease_without_a_statement_clears_the_routes(lease_service, rotated):
    # rv-4698-1 item 7: stated, then a renewal returns READY with no
    # statement, then refused. Both activation paths: the in-place refresh of
    # an unchanged route, and the drain-and-swap of a rotated one.
    service = lease_service.service
    stated = _stated(_lease())
    adapter = await _activate(lease_service, stated)
    await service.generate_with_messages(messages=copy.deepcopy(QUESTION), images=[PNG])
    assert len(adapter.sent) == 1
    unstated = dataclasses.replace(
        stated,
        model_statement=None,
        route=InferenceRoute(
            endpoint=SecretStr("https://lease.invalid/v2"), model=LEASE_MODEL,
            api_key=SecretStr("rotated-route-key"),
        ) if rotated else stated.route,
    )

    async def touch(lease_id):
        await service.activate_inference_lease(unstated, capabilities=WITH_VISION, touch_lease=touch)
        return unstated

    await service.activate_inference_lease(stated, capabilities=WITH_VISION, touch_lease=touch)
    with pytest.raises(VisionAdmissionRefused) as excinfo:
        await service.generate_with_messages(messages=copy.deepcopy(QUESTION), images=[PNG])
    assert _refusal(excinfo).check == LEASE_MODEL_EVIDENCE
    assert len(adapter.sent) == 1
    assert service.get_backend_status()["lease_vision_statement"] == "unstated"


# --- a lease's 400 ----------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("library", [openai, anthropic], ids=["openai", "anthropic"])
async def test_a_lease_400_is_marked_as_the_provider_rejecting_the_request(lease_service, library):
    rejected = _status_error(library, 400, MALFORMED)
    error = await _a_lease_call_failing_with(lease_service, rejected)
    assert type(error) is LLMServiceError and request_rejected(error)
    assert str(error) == LEASE_REJECTED_TEXT
    assert error.__cause__ is rejected
    assert lease_service.service.get_backend_status()["last_remote_error"] == "BadRequestError"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [
    lambda: _status_error(openai, 500, MALFORMED),
    lambda: _status_error(openai, 400, PLAN_LIMIT),
    _wrapped_400,
], ids=["status-500", "plan-limit-400", "wrapped-400"])
async def test_any_other_lease_failure_stays_the_generic_unmarked_failure(lease_service, failure):
    # rv-4722-2: a plan-limit window wears a 400 but is not a rejection, and
    # a wrapper is read by its own type, never by its cause.
    error = await _a_lease_call_failing_with(lease_service, failure())
    assert type(error) is LLMServiceError and not request_rejected(error)
    assert REQUEST_REJECTED_ATTR not in vars(error)
    assert str(error) == lease_service.service._managed_remote_failure_message


@pytest.mark.asyncio
async def test_a_lease_refusal_is_raised_as_itself_and_never_marked(lease_service):
    # The refusal is an LLMServiceError subclass: marking reads only an exact
    # LLMServiceError, and the lease path marks nothing but the 400.
    await _activate(lease_service, _stated(_lease(), TEXT_ONLY))
    with pytest.raises(VisionAdmissionRefused) as excinfo:
        await lease_service.service.generate_with_messages(
            messages=copy.deepcopy(QUESTION), images=[PNG])
    assert REQUEST_REJECTED_ATTR not in vars(excinfo.value) and not request_rejected(excinfo.value)


@pytest.mark.asyncio
async def test_a_streaming_lease_400_stays_unmarked(lease_service):
    # rv-4714-1 case 4: the streaming walks stay unmarked.
    adapter = await _activate(lease_service, _stated(_lease()))

    async def rejected_stream(**_kwargs):
        raise _status_error(openai, 400, MALFORMED)
        yield  # pragma: no cover - makes this an async generator

    adapter.get_streaming_response_with_tools = rejected_stream
    with pytest.raises(Exception) as excinfo:
        await _drain(lease_service.service.stream_with_tool_detection(
            messages=[{"role": "user", "content": "hello"}]))
    assert REQUEST_REJECTED_ATTR not in vars(excinfo.value) and not request_rejected(excinfo.value)


# --- the backend status -----------------------------------------------------


def _subclassed(lease):
    return _SubclassedLease(**{field.name: getattr(lease, field.name) for field in dataclasses.fields(lease)})


@pytest.mark.asyncio
@pytest.mark.parametrize(("capabilities", "lease", "expected"), [
    (WITH_VISION, lambda: _stated(_lease(), IMAGE_AND_TEXT), "admits"),
    (WITH_VISION, lambda: _stated(_lease(), None), "unstated"),
    (WITH_VISION, lambda: _subclassed(_stated(_lease(), IMAGE_AND_TEXT)), "unstated"),
    (WITH_VISION, lambda: _stated(_lease(), TEXT_ONLY), "contradicts_request"),
    (WITHOUT_VISION, lambda: _stated(_lease(), IMAGE_AND_TEXT), "not_requested"),
    (WITHOUT_VISION, lambda: _stated(_lease(), TEXT_ONLY), "not_requested"),
], ids=["admits", "unstated", "subclass", "contradicts", "not-requested-stated", "not-requested-text"])
async def test_the_backend_status_names_the_lease_statement_by_a_fixed_value(
    lease_service, capabilities, lease, expected,
):
    service = lease_service.service
    assert service.get_backend_status()["lease_vision_statement"] == "no_lease"
    await _activate(lease_service, lease(), capabilities)
    status = service.get_backend_status()
    assert status["lease_vision_statement"] == expected
    # The lease stays active: a statement against the request strands nothing.
    assert status["remote_active"] is True


# --- persistence and restore -----------------------------------------------


class _StatingProvider(_Provider):
    """The coordinator tests' provider, stating ``statement`` on READY leases."""

    def __init__(self, *args, statement=IMAGE_AND_TEXT, **kwargs):
        super().__init__(*args, **kwargs)
        self.statement = statement

    def _with_statement(self, lease):
        if lease.state is not InferenceLeaseState.READY:
            return lease
        return _stated(lease, self.statement)

    async def acquire(self, request, quote):
        return self._with_statement(await super().acquire(request, quote))

    async def status(self, owner_id, lease_id):
        return self._with_statement(await super().status(owner_id, lease_id))

    async def touch(self, owner_id, lease_id):
        return self._with_statement(await super().touch(owner_id, lease_id))


async def _persisted_ready(statement=IMAGE_AND_TEXT):
    provider = _StatingProvider("runpod", total="0.20", ready_seconds=10, statement=statement)
    provider.acquire_state = InferenceLeaseState.READY
    first, persisted = _coordinator({"runpod": provider})
    ready = await first.acquire(_request())
    return provider, ready, persisted[-1]


@pytest.mark.asyncio
async def test_a_persisted_statement_is_rebuilt_through_the_constructor_and_never_admits():
    _provider, ready, payload = await _persisted_ready()
    assert payload["lease"]["model_statement"] == ready.model_statement.to_public_dict()
    record = InferenceLeaseRecord.from_persisted_dict(payload, owner_id="agent-1")
    # The rebuilt lease is a PENDING reference: no route, no statement, so it
    # can admit nothing until the provider's READY lease is re-fetched.
    assert record.lease.state is InferenceLeaseState.PENDING
    assert record.lease.model_statement is None
    restored = record.restored_statement
    assert type(restored.statement) is InferenceModelStatement
    assert restored.statement == ready.model_statement


@pytest.mark.asyncio
async def test_a_persisted_ready_lease_that_stated_nothing_is_kept_as_stating_nothing():
    _provider, _ready, payload = await _persisted_ready(statement=None)
    assert payload["lease"]["model_statement"] is None
    record = InferenceLeaseRecord.from_persisted_dict(payload, owner_id="agent-1")
    assert record.restored_statement is not None and record.restored_statement.statement is None


@pytest.mark.asyncio
@pytest.mark.parametrize("corrupt", [
    {"input_modalities": ["audio"]},
    {"input_modalities": "image"},
    {"input_modalities": []},
    {"basis": "guessed"},
    {"lease_id": "another-lease"},
    {"model": "another-model"},
    {"extra": "field"},
    None,  # the basis key removed
], ids=["unknown-modality", "string-modalities", "no-modalities", "unknown-basis",
        "other-lease", "other-model", "extra-key", "missing-key"])
async def test_a_persisted_statement_the_constructor_refuses_counts_as_absent(caplog, corrupt):
    # rv-4698-2 item 2: it does not fail the restore; the re-fetched READY
    # lease's statement is then recorded as added.
    provider, _ready, payload = await _persisted_ready()
    statement = dict(payload["lease"]["model_statement"])
    if corrupt is None:
        del statement["basis"]
    else:
        statement.update(corrupt)
    damaged = {**payload, "lease": {**payload["lease"], "model_statement": statement}}
    caplog.set_level("WARNING", logger=LEASES_LOGGER)
    record = InferenceLeaseRecord.from_persisted_dict(damaged, owner_id="agent-1")
    assert record.restored_statement is not None and record.restored_statement.statement is None
    llm = _LLMService()
    second, _saved = _coordinator({"runpod": provider}, llm_service=llm)
    restored = await second.restore(damaged)
    assert llm.activated is restored and restored.accepts_input(IMAGE) is True
    notes = [r.getMessage() for r in caplog.records if r.name == LEASES_LOGGER]
    assert any("could not be rebuilt" in note for note in notes)
    assert any(f"{restored.lease_id} model statement" in note and "(added)" in note for note in notes)
    # Identifiers and an enumerated kind only, never a stored value.
    for value in ("audio", "guessed", "another-lease", "another-model", "field", "image", "provider_catalog"):
        assert not any(value in note for note in notes), value


@pytest.mark.asyncio
async def test_a_persisted_statement_on_a_lease_that_was_not_ready_is_ignored():
    _provider, _ready, payload = await _persisted_ready()
    damaged = {**payload, "lease": {**payload["lease"], "state": "pending"}}
    record = InferenceLeaseRecord.from_persisted_dict(damaged, owner_id="agent-1")
    assert record.restored_statement is None and record.lease.model_statement is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("persisted", "refetched", "kind"), [
    (IMAGE_AND_TEXT, IMAGE_AND_TEXT, None),
    (IMAGE_AND_TEXT, TEXT_ONLY, "changed"),
    (IMAGE_AND_TEXT, None, "withdrawn"),
    (None, IMAGE_AND_TEXT, "added"),
    (None, None, None),
])
async def test_restore_logs_a_differing_statement_and_the_refetched_one_governs(
    caplog, persisted, refetched, kind,
):
    provider, _ready, payload = await _persisted_ready(statement=persisted)
    provider.statement = refetched
    llm = _LLMService()
    second, saved = _coordinator({"runpod": provider}, llm_service=llm)
    caplog.set_level("WARNING", logger=LEASES_LOGGER)
    restored = await second.restore(payload)
    assert llm.activated is restored
    assert restored.accepts_input(IMAGE) is (None if refetched is None else IMAGE in refetched)
    notes = [record.getMessage() for record in caplog.records
             if record.name == LEASES_LOGGER and "model statement" in record.getMessage()]
    if kind is None:
        assert notes == []
    else:
        (note,) = notes
        assert restored.lease_id in note and f"({kind})" in note
        # Identifiers and an enumerated kind only, never the stated values.
        assert "image" not in note and "provider_catalog" not in note
    expected = restored.model_statement.to_public_dict() if refetched is not None else None
    assert saved[-1]["lease"]["model_statement"] == expected
    assert second.current_record.restored_statement is None


@pytest.mark.asyncio
async def test_a_restore_that_finds_the_lease_ended_records_no_difference(caplog):
    provider, _ready, payload = await _persisted_ready()
    provider.status_state = InferenceLeaseState.FAILED
    llm = _LLMService()
    second, saved = _coordinator({"runpod": provider}, llm_service=llm)
    caplog.set_level("WARNING", logger=LEASES_LOGGER)
    restored = await second.restore(payload)
    assert restored.state is InferenceLeaseState.FAILED and llm.activated is None
    assert not [r for r in caplog.records if "model statement" in r.getMessage()]
    assert saved[-1]["lease"]["model_statement"] is None


@pytest.mark.asyncio
async def test_a_lease_whose_provider_stated_its_model_can_still_be_released():
    # Only a READY lease may carry a statement: the releasing record drops it,
    # or the release could never reach the provider and capacity keeps billing.
    provider = _StatingProvider("runpod", total="0.20", ready_seconds=10)
    provider.acquire_state = InferenceLeaseState.READY
    coordinator, persisted = _coordinator({"runpod": provider})
    ready = await coordinator.acquire(_request())
    assert ready.model_statement is not None
    released = await coordinator.release(ready.lease_id)
    assert released.state is InferenceLeaseState.RELEASED and provider.release_calls == 1
    releasing = [payload["lease"] for payload in persisted
                 if payload and payload["lease"] and payload["lease"]["state"] == "releasing"]
    assert releasing and releasing[-1]["model_statement"] is None
